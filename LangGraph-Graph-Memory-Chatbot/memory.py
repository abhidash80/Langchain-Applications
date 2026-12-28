"""Neo4j storage: each user's chat list and a knowledge graph.

Graph model
    (:ChatUser)-[:HAS_CHAT]->(:Chat)
    (:ChatEntity)-[:RELATES {type}]->(:ChatEntity)

Messages and agent state are not stored here: the LangGraph checkpointer keeps
them under its own Checkpoint* labels, one thread per chat.

Values are always passed as parameters, never formatted into Cypher.
"""

import re
from typing import Any

import certifi
from neo4j import GraphDatabase, TrustCustomCAs

CONSTRAINTS = [
    "CREATE CONSTRAINT chat_user_id IF NOT EXISTS FOR (u:ChatUser) REQUIRE u.id IS UNIQUE",
    "CREATE CONSTRAINT chat_id IF NOT EXISTS FOR (c:Chat) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT study_topic_key IF NOT EXISTS "
    "FOR (t:StudyTopic) REQUIRE (t.user_id, t.key) IS UNIQUE",
    "CREATE CONSTRAINT chat_entity_key IF NOT EXISTS "
    "FOR (e:ChatEntity) REQUIRE (e.user_id, e.key) IS UNIQUE",
]


class GraphMemory:
    def __init__(self, uri: str, username: str, password: str, database: str):
        options: dict[str, Any] = {}
        scheme, _, address = uri.partition("://")
        if scheme.endswith("+s"):
            # Verify TLS against certifi's CA bundle. Some Windows certificate
            # stores do not yet hold the root that signs Neo4j Aura certificates.
            uri = f"{scheme.removesuffix('+s')}://{address}"
            options = {"encrypted": True, "trusted_certificates": TrustCustomCAs(certifi.where())}

        self.database = database
        # Silence "label does not exist yet" notices, which are expected on a new database.
        self.driver = GraphDatabase.driver(
            uri, auth=(username, password), notifications_min_severity="OFF", **options
        )
        self.driver.verify_connectivity()
        for statement in CONSTRAINTS:
            self._run(statement)

    def _run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        result = self.driver.execute_query(query, parameters_=params, database_=self.database)
        return [record.data() for record in result.records]

    def close(self) -> None:
        self.driver.close()

    # Chat list

    def touch_chat(self, user_id: str, chat_id: str, first_message: str) -> None:
        """Register a chat, or move it to the top of the recent list."""
        self._run(
            """
            MERGE (u:ChatUser {id: $user_id})
            MERGE (c:Chat {id: $chat_id})
              ON CREATE SET c.title = left($title, 60)
            MERGE (u)-[:HAS_CHAT]->(c)
            SET c.updated_at = datetime()
            """,
            user_id=user_id,
            chat_id=chat_id,
            title=first_message,
        )

    def chats(self, user_id: str, limit: int = 20) -> list[dict[str, str]]:
        return self._run(
            """
            MATCH (:ChatUser {id: $user_id})-[:HAS_CHAT]->(c:Chat)
            RETURN c.id AS id, c.title AS title
            ORDER BY c.updated_at DESC LIMIT $limit
            """,
            user_id=user_id,
            limit=limit,
        )

    # Study progress

    def record_answer(self, user_id: str, topic: str, correct: bool) -> None:
        topic = " ".join(topic.split())[:80]
        self._run(
            """
            MERGE (u:ChatUser {id: $user_id})
            MERGE (t:StudyTopic {user_id: $user_id, key: $key})
              ON CREATE SET t.name = $topic, t.attempts = 0, t.correct = 0
            MERGE (u)-[:STUDIES]->(t)
            SET t.attempts = t.attempts + 1, t.correct = t.correct + $point,
                t.updated_at = datetime()
            """,
            user_id=user_id,
            key=topic.lower(),
            topic=topic,
            point=1 if correct else 0,
        )

    def study_progress(self, user_id: str) -> list[dict[str, Any]]:
        return self._run(
            """
            MATCH (t:StudyTopic {user_id: $user_id})
            RETURN t.name AS topic, t.correct AS correct, t.attempts AS attempts
            ORDER BY toFloat(t.correct) / t.attempts, t.updated_at
            """,
            user_id=user_id,
        )

    # Knowledge graph

    def remember(self, user_id: str, facts: list[dict[str, Any]]) -> None:
        for fact in facts:
            subject, obj = fact["subject"].strip(), fact["object"].strip()
            relation = fact["relation"].strip().lower().replace(" ", "_")
            if not (subject and relation and obj):
                continue
            if fact.get("replaces_previous"):
                self._run(
                    """
                    MATCH (:ChatEntity {user_id: $user_id, key: $subject_key})
                          -[r:RELATES {type: $relation}]->()
                    DELETE r
                    """,
                    user_id=user_id,
                    subject_key=subject.lower(),
                    relation=relation,
                )
            self._run(
                """
                MERGE (s:ChatEntity {user_id: $user_id, key: $subject_key})
                  ON CREATE SET s.name = $subject
                MERGE (o:ChatEntity {user_id: $user_id, key: $object_key})
                  ON CREATE SET o.name = $object
                MERGE (s)-[r:RELATES {type: $relation}]->(o)
                SET r.updated_at = datetime()
                """,
                user_id=user_id,
                subject=subject,
                subject_key=subject.lower(),
                object=obj,
                object_key=obj.lower(),
                relation=relation,
            )

    def facts(self, user_id: str, text: str = "", limit: int = 40) -> list[dict[str, str]]:
        """Return facts, putting those that mention a word from `text` first."""
        words = [w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w != "user"]
        return self._run(
            """
            MATCH (s:ChatEntity {user_id: $user_id})-[r:RELATES]->(o:ChatEntity)
            WITH s, r, o,
                 size([w IN $words WHERE s.key CONTAINS w OR o.key CONTAINS w]) AS hits
            RETURN s.name AS subject, r.type AS relation, o.name AS object
            ORDER BY hits DESC, r.updated_at DESC
            LIMIT $limit
            """,
            user_id=user_id,
            words=words,
            limit=limit,
        )

    def forget_user(self, user_id: str) -> None:
        """Delete this user's chat list and knowledge graph."""
        self._run("MATCH (e:ChatEntity {user_id: $user_id}) DETACH DELETE e", user_id=user_id)
        self._run("MATCH (t:StudyTopic {user_id: $user_id}) DETACH DELETE t", user_id=user_id)
        self._run(
            """
            MATCH (u:ChatUser {id: $user_id})
            OPTIONAL MATCH (u)-[:HAS_CHAT]->(c:Chat)
            DETACH DELETE c, u
            """,
            user_id=user_id,
        )
