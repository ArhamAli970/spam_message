import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import nltk

df=pd.read_csv("spam.csv",encoding="latin1")

#cleaning  , eda, textpreprocesing,model,evaluaton,improve,website,deploy


# 1)  cleaning

# print(df.shape)
# print(df.isnull().sum())

df.drop(columns=["Unnamed: 2","Unnamed: 3","Unnamed: 4"],inplace=True)

#rename
df.rename(columns={"v1":"target","v2":"text"},inplace=True)

# print(df.sample(5))
 
from sklearn.preprocessing import LabelEncoder
lb=LabelEncoder()

df["target"]=lb.fit_transform(df["target"])

df.drop_duplicates(inplace=True,keep="first")
# print(df.duplicated().sum())


# Exploratory data Analysis 
# print(df["target"].value_counts(normalize=True))


# plt.pie(df["target"].value_counts(normalize=True))
# plt.show()
# sns.countplot(x=df["target"])
# plt.show()


#DATA IS IMABALANCED 


import nltk
import nltk.tokenize as t
nltk.download('punkt')
nltk.download('punkt_tab')




df["num_char"]=df["text"].apply(lambda x: len(t.word_tokenize(x)))
df["num_sent"]=df["text"].apply(lambda x: len(t.sent_tokenize(x)))
df["sent_len"]=df["text"].apply(lambda x: len(x))


# print(df.sample())

# print(df[df["target"]==0][["num_char","num_sent","sent_len"]].describe())

# sns.histplot(df[df["target"]==0]["num_char"])
# sns.histplot(df[df["target"]==1]["num_char"],color="red")
# sns.heatmap(df.corr(numeric_only=True),annot=True)
# plt.show()
# print(df.sample(10)[["target","text"]])


print(df["text"].shape)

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
    nltk.download('stopwords')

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
    
    # return txt


df["text"]=df["text"].apply(tfm)

# print(df.sample(5)["text"])
#hich text come how many times

# from wordcloud import WordCloud
# import matplotlib.pyplot as plt

# wc=WordCloud(background_color="white",min_font_size=10)
# wc.generate(df[df["target"]==1]['text'].str.cat(sep=" "))
# plt.imshow(wc)


# print()
# words=[]
# for msg in df[df["target"]==1]["text"].tolist():
#     for word in msg.split():
#         words.append(word)

# # print(words)

# from collections import Counter
# print(Counter(words).most_common(30))

#same for ham 






#MODEL BUILDING 
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=3000)

x=cv.fit_transform(df["text"]).toarray()
# print(np.max(x))
# from sklearn.preprocessing import MinMaxScaler
# mn=MinMaxScaler()
# x=mn.fit_transform(x)

y=df["target"]

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.2,random_state=1)

from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
from sklearn.metrics import accuracy_score,precision_score,confusion_matrix

bnb=BernoulliNB()

bnb.fit(x_train,y_train)
print(accuracy_score(y_test,bnb.predict(x_test)))
print(confusion_matrix (y_test,bnb.predict(x_test)))


#MODEL IMPROVE   -> cont vectorizer mai max words 3000   , minmaxxlassifier (not much improve )




# import pickle

# with open("fnc.pkl","wb") as f:
    # pickle.dump(tfm,f)

# with open("mod.pkl","wb") as f:
#     pickle.dump(bnb,f)

# with open("cv.pkl","wb") as f:
#     pickle.dump(cv,f)