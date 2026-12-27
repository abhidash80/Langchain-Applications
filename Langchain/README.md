# Langchain

## Environment Setup

### 1. Accept Conda Terms of Service

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2
```

### 2. Create Conda Environment with Python 3.10

```bash
conda create --prefix "C:\Users\AbhijitDash\Documents\GitHub\Langchain\env" python=3.10 -y
```

### 3. Activate the Environment

```bash
conda activate C:\Users\AbhijitDash\Documents\GitHub\Langchain\env
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Dependencies

| Package | Version |
|---|---|
| langchain | 1.3.11 |
| langchain-core | 1.4.8 |
| langgraph | 1.2.6 |
| langsmith | 0.9.3 |
| pydantic | 2.13.4 |
