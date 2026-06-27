import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib

data = {
    'initial_weight': [25,30,28,35,22,40,33,27,31,29,26,32,34,23,38,36,24,39,37,41],
    'age_days': [120,150,140,180,100,210,160,130,145,155,125,170,190,110,200,175,115,205,185,220],
    'feed_silase': [80,95,88,110,70,130,100,85,92,98,82,105,115,75,125,108,78,128,118,135],
    'feed_concentrate': [40,50,45,60,35,70,55,42,48,52,41,58,62,36,68,57,39,72,65,75],
    'gender': ['male','female','male','male','female','male','female','male','female','male',
               'male','female','male','female','male','female','male','female','male','female'],
    'pen_category': ['Fattening','Fattening','Kawin','Fattening','Kawin','Fattening',
                     'Melahirkan','Fattening','Kawin','Fattening','Fattening','Kawin',
                     'Fattening','Melahirkan','Fattening','Kawin','Fattening','Melahirkan',
                     'Fattening','Kawin'],
    'weight_gain': [8.5,7.2,9.0,11.2,6.5,13.5,9.8,8.0,7.8,10.2,8.9,10.5,12.0,7.0,14.0,
                    11.5,8.2,12.8,13.0,9.5]
}
df = pd.DataFrame(data)

le_gender = LabelEncoder()
le_pen = LabelEncoder()
df['gender_enc'] = le_gender.fit_transform(df['gender'])
df['pen_enc'] = le_pen.fit_transform(df['pen_category'])

X = df[['initial_weight','age_days','feed_silase','feed_concentrate','gender_enc','pen_enc']]
y = df['weight_gain']

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X, y)

joblib.dump(model, 'model.pkl')
joblib.dump(le_gender, 'le_gender.pkl')
joblib.dump(le_pen, 'le_pen.pkl')

print("✅ Model dan encoders berhasil disimpan.")
