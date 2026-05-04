import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from textblob import TextBlob
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud

df = pd.read_csv('Processed_Sentiment_Dataset.csv')

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    
    if polarity > 0:
        return 'positive'
    elif polarity < 0:
        return 'negative'
    else:
        return 'neutral'
    
df['NLP_Sentiment'] = df['Clean_Text'].apply(get_sentiment)


cm = confusion_matrix(df['Sentiment'], df['NLP_Sentiment'])


accuracy = accuracy_score(df['Sentiment'], df['NLP_Sentiment'])

print(df[['Text','Sentiment', 'NLP_Sentiment']].head(10))

print('Accuracy:', accuracy)

print(classification_report(df['Sentiment'], df['NLP_Sentiment']))

print(cm)




sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=['positive','negative','neutral'],
            yticklabels=['positive','negative','neutral'])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix Heatmap")
plt.show()


df['Sentiment'].value_counts().plot(kind='bar')

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()


sns.countplot(x='Sentiment', hue='NLP_Sentiment', data=df)

plt.title("Sentiment vs NLP Sentiment")
plt.show()



text = " ".join(df['Clean_Text'])

wordcloud = WordCloud(width=800, height=400).generate(text)

plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Word Cloud")
plt.show()

sns.countplot(x='Platform', hue='Sentiment', data=df)

plt.title("Sentiment by Platform")
plt.xticks(rotation=45)
plt.show()