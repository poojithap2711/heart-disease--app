import pickle
import streamlit as st
import numpy as np
import pandas as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler

#load model
model = pickle.load(open('rf_model','rb'))

#title
st.title('Heart attack risk classification app')

#Input variables
#Age,RestingBP,Cholestrol,FastingBS,MaxHR,OLdpeak
Age = st.number_input('Age',min_value=20,max_value=100,value=25)
RestingBP = st.number_input('RestingBP',min_value=0,max_value=300,value=100)
Cholestrol = st.number_input('Cholestrol',min_value=0,max_value=600,value=100)
MaxHR = st.number_input('MaxHR',min_value=60,max_value=600,value=250)
Oldpeak = st.number_input('Oldpeak',min_value=3,max_value=10,value=2)
FastingBS = st.selectbox('FastingBS',('0','1'))
gender = st.selectbox('Gender',('M','F'))
ChestPainType = st.selectbox('ChestPainType',('ATA','NAP','ASY','TA'))
RestingECG = st.selectbox('RestingECG',('Normal','ST','LVH'))
ExerciseAngina = st.selectbox('ExerciseAngina',('N','Y'))
ST_Slope = st.selectbox('ST_Slope',('Up','Flat','Down'))

#Encoding
#ExcerciseAngina:Label encoder
Exercise_Angina = 1 if ExerciseAngina =='Y' else 0

#Sex_F Sex_M get dummies
Sex_F = 1 if gender =='F' else 0
Sex_M = 1 if gender =='M' else 0

#ChestPainType,RestingECG,ST_Slope
ChestPainType_dict ={'ATA':0,'NAP':1,'ASY':2,'TA':3}
Chest_PainType =ChestPainType_dict[ChestPainType]

RestingECG_dict = {'Normal':0,'ST':1,'LVH':2}
RestingECG = RestingECG_dict[RestingECG]

ST_Slope_dict = {'Up':0,'Flat':1,'Down':2}
st_Slope = ST_Slope_dict[ST_Slope]

#create a dataframe
input_features =pd.Dataframe({
    'Age':[Age],
    'RestingBP':[RestingBP],
    'Cholestrol':[Cholestrol],
    'FastingBS':[FastingBS],
    'MaxHR':[MaxHR],
    'Oldpeak':[Oldpeak],
    'ExerciseAgina':[ExerciseAngina],
    'Sex_F':[Sex_F],
    'Sex_M':[Sex_M],
    'ChestPainType':[Chest_PainType],
    'st_Slope':[st_Slope]

})

#Scaling
scaler =StandardScaler()
input_features[['Age','RestingBP','Cholestrol','MaxHR','Oldpeak']] = scaler.fit_transform(input_features[['Age','RestingBP','Cholestrol','MaxHR','Oldpeak']])

if st.button('Predict'):
  predictions = model.predict(input_features)
  if predictions ==1:
    st.error('Heart attack risk is high')
  else:
    st.success('Heart attack risk is low')


