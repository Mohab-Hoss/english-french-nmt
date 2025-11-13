
import tensorflow as tf
import numpy as np
import pickle
import sys

model = tf.keras.models.load_model("nmt_model.h5", compile=False)
tokenizers = pickle.load(open("tokenizers.pkl","rb"))
eng_tok, fra_tok = tokenizers["eng"], tokenizers["fra"]
max_len = 20

def translate(sentence):
    seq = eng_tok.texts_to_sequences([sentence])
    seq = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_len, padding='post')
    pred = model.predict(seq)[0]
    ids = np.argmax(pred, axis=1)
    return fra_tok.sequences_to_texts([ids])[0]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python translate.py "Hello world"")
    else:
        print(translate(sys.argv[1]))
