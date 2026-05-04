import pandas as pd 

df  = pd.read_csv("Sentiment_Dataset.csv")


#print(df['Sentiment'].unique())

#df['Sentiment'] = df['Sentiment'].str.lower()

df.rename(columns={'Sentiment':'Emotion'}, inplace = True)
#replaceed Sentimental column with Emotion due to the fact that the dataset contains more than just positive and negative sentiments, it also includes emotions such as joy, sadness, anger, etc.
df['Emotion'] = df['Emotion'].str.strip().str.lower()

df['Clean_Text']= df['Text'].str.lower()

#print(df.columns)

sentiment_map = {
    # Positive emotions
    'positive': 'positive',
    'joy': 'positive',
    'happiness': 'positive',
    'love': 'positive',
    'excitement': 'positive',
    'gratitude': 'positive',
    'admiration': 'positive',
    'affection': 'positive',
    'contentment': 'positive',
    'serenity': 'positive',
    'enthusiasm': 'positive',
    'optimism': 'positive',
    'pride': 'positive',
    'amusement': 'positive',
    'enjoyment': 'positive',
    'inspiration': 'positive',
    'confidence': 'positive',

    # Negative emotions
    'negative':'negative',
    'anger': 'negative',
    'sadness': 'negative',
    'fear': 'negative',
    'disgust': 'negative',
    'frustration': 'negative',
    'grief': 'negative',
    'loneliness': 'negative',
    'jealousy': 'negative',
    'resentment': 'negative',
    'anxiety': 'negative',
    'regret': 'negative',
    'despair': 'negative',
    'helplessness': 'negative',
    'boredom': 'negative',
    'hate': 'negative',
    'bad': 'negative',

    # Neutral emotions
    'neutral': 'neutral',
    'calmness': 'neutral',
    'indifference': 'neutral',
    'acceptance': 'neutral',
    'curiosity': 'neutral',
    'confusion': 'neutral',
    'ambivalence': 'neutral'
}

df['Sentiment']= df['Emotion'].map(sentiment_map)

#print(df[['Emotion','Sentiment']].head(20))

#print(df['Sentiment'].isna().sum())

#print(df['Sentiment'].value_counts())

def map_remaining_emotions(emotion):
    if pd.isna(emotion):
        return 'neutral'
    
    emotion = str(emotion)
    
    # Positive keywords
    if any(word in emotion for word in ['joy', 'happy', 'love', 'excite', 'gratitude', 'hope', 'inspire', 'confidence']):
        return 'positive'
    
    # Negative keywords
    elif any(word in emotion for word in ['sad', 'anger', 'fear', 'hate', 'grief', 'lonely', 'regret', 'pain', 'despair']):
        return 'negative'
    
    # Neutral fallback
    else:
        return 'neutral'
    
df['Sentiment'] = df.apply(
    lambda row: map_remaining_emotions(row['Emotion']) if pd.isna(row['Sentiment']) else row['Sentiment'],
    axis=1
)

#print(df['Sentiment'].value_counts())

#print(df.duplicated().sum())

df.to_csv("Cleaned_Sentiment_Dataset.csv", index=False)