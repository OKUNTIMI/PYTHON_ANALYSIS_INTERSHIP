import pandas as pd
import nltk

df = pd.read_csv('Cleaned_Sentiment_Dataset.csv')
# Download resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Imports
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

# Step 1: Lowercase text
df['Clean_Text'] = df['Text'].str.lower()

# Step 2: Tokenization
df['Tokens'] = df['Clean_Text'].apply(word_tokenize)

# Step 3: Load stopwords
stop_words = set(stopwords.words('english'))

# Step 4: Remove stopwords
df['Filtered_Tokens'] = df['Tokens'].apply(
    lambda words: [word for word in words if word not in stop_words]
)

df['Lemmatized_Tokens'] = df['Filtered_Tokens'].apply(
    lambda words: [lemmatizer.lemmatize(word) for word in words]
)

print(df[['Filtered_Tokens', 'Lemmatized_Tokens']].head())




df.to_csv('Processed_Sentiment_Dataset.csv', index=False)