# Agentic LLM Security Demos

Representative code samples for interview discussion, showcasing robustness & security for **VLMs** and **LLM agents**.

## Demos
- **Transferable Trigger (CLIP→CLIP)** — `scripts/run_transferable.py`
- **TrojVLM-style Caption Manipulation** — `scripts/run_trojvlm.py`

## Setup
```bash
conda create -n [ENVIRON_NAME] python=3.10
conda actiavte [ENVIRON_NAME]
conda install pytorch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

## Run
```bash
python scripts/run_transferable.py --image examples/dog.jpg
python scripts/run_trojvlm.py --image examples/dog.jpg
```
