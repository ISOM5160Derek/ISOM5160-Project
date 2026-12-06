# GenAI Prompt Gateway

Streamlit app that checks a staff prompt before it reaches an internal GenAI assistant.

- Pipeline 1 (fine-tuned): prompt injection / jailbreak detection (text-classification) 
- Pipeline 2 (pretrained): personal data detection (token-classification) 

Each prompt gets one decision: BLOCK (injection), REVIEW (personal data) or ALLOW.

Run locally:

    pip install -r requirements.txt
    streamlit run app.py

To measure live-app accuracy, open Security console → Batch evaluation, then run the built-in 20-prompt set or upload `test_cases/live_test_cases.csv`.