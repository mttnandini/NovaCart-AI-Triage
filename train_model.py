from pathlib import Path
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from triage import weak_label
ROOT=Path(__file__).parent

def train():
 df=pd.read_csv(ROOT/'data'/'feedback.csv')
 df=df.dropna(subset=['text']).drop_duplicates(subset=['text']).copy()
 df['weak_category']=df.text.map(weak_label)
 model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=12000,strip_accents='unicode'),LogisticRegression(max_iter=500,class_weight='balanced'))
 model.fit(df.text.astype(str),df.weak_category)
 joblib.dump(model,ROOT/'model.joblib')
 print('Training records:',len(df),'(real customer text, automatically assigned labels)')
 print(df.weak_category.value_counts().to_string())
 print('No validated accuracy reported: no human-labeled evaluation set.')
if __name__=='__main__':train()
