from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences
word_index=imdb.get_word_index()
rev_word_ind={v:k for k,v in word_index.items()}
model=load_model('sentimentmodel.h5')
#creating a function to preprocess input text
def text_preprocess(text):
    words=text.lower().split()
    encoded=[word_index.get(word,2)+3 for word in words]
    padded=pad_sequences([encoded],maxlen=500)
    return padded
#function to decode reviews
def decode_text(data):
    return ' '.join(rev_word_ind.get(i+3,'?') for i in data)
def prediction(text):
    review=text_preprocess(text)
    pred=model.predict(review)
    if pred[0][0]>=0.5:
        sentiment='Positive'
    else:
        sentiment='Negative'
    return text,sentiment,pred[0][0]
import streamlit as st
st.set_page_config(page_title='Movie sentiment analysis')
st.header('Welcome to Movie Sentiment Analyser')
st.subheader('enter your opinion about the movie')
with st.container(border=True):
    text=st.text_area('Enter your comment')
    if st.button('submit'):
        t,s,p=prediction(text)
        st.header(s)
