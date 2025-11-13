
# English→French Neural Machine Translation (Seq2Seq + Attention)

This project trains an NMT model using a sequence‑to‑sequence LSTM with attention.

## Files
- `nmt_training.ipynb` — Training notebook  
- `app.py` — Streamlit translator  
- `translate.py` — Command‑line translator  
- `data/eng-fra.csv` — Parallel corpus  

## Train
Open and run the notebook.

## Translate
### Streamlit
```
streamlit run app.py
```

### Command Line
```
python translate.py "Hello"
```
