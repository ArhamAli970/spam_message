import streamlit as st
import pickle
import nltk
import nltk.tokenize as t


def tfm(txt):
    #lower
    txt=txt.lower()
    #tokenize - array of words
    txt=nltk.word_tokenize(txt)
    #removing special chars 
    y=[]
    for i in txt:
        if i.isalnum():
            y.append(i)
    txt=y[:]

    y.clear()
    #removing stop words 
    import string
    from nltk.corpus import stopwords
    # nltk.download('stopwords')

    for i in txt:
        if i not in string.punctuation and i not in stopwords.words("english"):
            y.append(i)
    txt=y[:]

    #stemmmig- hike,hinking,hiked  -> hik
    y.clear()
    from nltk.stem.porter import PorterStemmer
    ps=PorterStemmer()
    for i in txt:
       y.append(ps.stem(i))  
    return " ".join(y)

with open("mod.pkl","rb") as f:
    mod=pickle.load(f)

with open("cv.pkl","rb") as f:
    cv=pickle.load(f)


st.title("Email/SMS Classifier")
sms=st.text_area("Enter the message")

if st.button("Predict"):
    transform_sms=tfm(sms)
    # print(transform_sms)
    tf=cv.transform([transform_sms])

    res=mod.predict(tf)
    if res[0]==1:
        st.header("Spam")
    else:
        st.header("Not Spam")

    

