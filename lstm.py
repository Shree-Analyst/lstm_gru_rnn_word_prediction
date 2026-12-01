import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences

# Load model & tokenizers
model = load_model('next_word_lstm_rnn.keras')
with open('tokenizer.pickle', 'rb') as file:
    tokenizer = pickle.load(file)

# Function to predict next word


def predict_next_word(model, tokenizer, text, max_seq_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) > max_seq_len:
        # Ensuring that sequence length matches max_seq_len
        token_list = token_list[-max_seq_len:]
    token_list = pad_sequences([token_list], maxlen=max_seq_len, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None


# streamlit app
st.title('Next Word Predictor with LSTM RNN')
input_text = st.text_input('Enter word sequence', 'To be or not to be')
if st.button('Predict Next Word'):
    st.write(
        f'Next Word: {predict_next_word(model, tokenizer, input_text, model.input_shape[1])}')
