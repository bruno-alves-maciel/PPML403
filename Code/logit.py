# -*- coding: utf-8 -*-
"""
Created on Wed Mar  6 14:45:50 2024

@author: ba493
"""

from statsmodels.formula.api import logit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pandas as pd
import os
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt
import zipfile

ROOT_DIR = os.getcwd() + r'/../'

ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']

def read_csv(path:str = ROOT_DIR+r'Output/', filename:str = r'complete-dl'):
    with zipfile.ZipFile(path+filename+'.zip', 'r') as zip_ref:
        zip_ref.extractall(path)
    dl = pd.read_csv(path+filename+'.csv', index_col=0)
    os.remove(path+filename+'.csv')
    return dl

dl = read_csv(path=ROOT_DIR+r'Output/',filename='temp21')
col = dl.columns[~dl.applymap(type).eq(str).any()]
col = [c for c in col if (dl[c]%1).sum()!=0]
for c in col:
    dl[c] = pd.to_numeric(dl[c])
    
dl.loc[dl['age']<3,'age']=3
    
def gen_loo_preds_for_state(state:str,
                            X: pd.DataFrame,
                            y: pd.Series(),
                            dt: pd.Series()):
    # Filter data to leave out the state we are going to make LOO predictions for.
      # This ensures no data from this state is used for training the model.
      #Try MD, sex==2
      
      
      X_filtered = X[dt.values != state]
      Y_filtered = y[dt.values != state]
      
      if (len(X_filtered) == 0) | (len(X[dt.values == state]) == 0):
          return len(X[dt.values == state])*[0]
      
#      clf = RandomForestClassifier(n_estimators=90,max_depth=14,min_samples_split=10,max_features=round(len(X_filtered.columns)/3),n_jobs=-1, random_state = 13, verbose=0)
      clf = LogisticRegression()
    
      clf.fit(X_filtered,Y_filtered)
      y_p = clf.predict_proba(X[dt.values == state])
      
      '''
      display = PrecisionRecallDisplay.from_estimator(
          clf, X[dt.values == state], y[dt.values == state], name="LinearSVC", plot_chance_level=True
      )
      _ = display.ax_.set_title("2-class Precision-Recall curve - "+state + " (#"+str(len(y_p))+")")
      plt.show()
      '''
      # Get feature importances
      #feature_importances = clf.feature_importances_
      
      if len(y_p) <= 1: return [0]
      try: y_p = [x[1] for x in y_p]
      except: return len(X[dt.values == state])*[0]
      #precision, recall, thresholds = precision_recall_curve(y[dt.values == state], y_p)
      del(clf,X,y,dt,X_filtered,Y_filtered)
      return y_p
  
#X = dl[dl.columns[~dl.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
X = dl[['sex','age','race4']]
y = dl['LGB_id']
w = dl['weight']
ohe = OneHotEncoder(dtype=bool,sparse_output=False)
s_X = ohe.fit_transform(X)
X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())

for state in pd.unique(dl['sitecode']):
    dl.loc[(dl['sitecode']==state),'General'] = gen_loo_preds_for_state(state, X, y, dl['sitecode'])

    
dl.reset_index(inplace=True,drop=True)

dl.to_csv(ROOT_DIR+r'Output/logit-est.csv')

dl['Truth'] = dl['LGB_id']*dl['weight']
dl['Estimate'] = dl['General']*dl['weight']

def logit(data:pd.DataFrame, X: pd.DataFrame,y:pd.Series):
    train = data.sample(frac=.8).index
    data_tr = data[data.index.isin(train)]
    data_te = data[~data.index.isin(train)]
    
    model_fe = logit(formula='LGB_id ~ C(sex) + C(race4) + C(age) + C(sitecode)', data=data_tr).fit()
    #model_fixed_effect = sm.Logit(y_train.values, X_train.values).fit()
    print(model_fe.summary())

    lr = LogisticRegression()
    lr.fit(X, y)
    y_pred = lr.predict(X)
    #print('Accuracy (fixed-effect as categorical):', accuracy_score(y_test, y_pred))

def compile_results(dl: pd.DataFrame(),est: str = 'General'):
    st = pd.DataFrame(pd.unique(dl['sitecode']),columns=['State'])
    st = dl.groupby(['sitecode','sex','race4','age'],as_index=False)[['weight','Truth','Estimate']].sum()
    st[est] = st['Estimate']/st['weight']
    st['T.Proportion'] = st['Truth']/st['weight']

    #Consider aggregates
    aux = st.groupby(['sitecode','sex','race4'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['age']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)

    #Aggregate Age and Race
    aux = st.groupby(['sitecode','sex'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['race4']='All'
    aux['age']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)

    #Aggregate Everything
    aux = st.groupby(['sitecode'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['sex']='All'
    aux['race4']='All'
    aux['age']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)

    #Consider aggregates - Sex and Race
    aux = st.groupby(['sitecode','age'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['sex']='All'
    aux['race4']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)

    #Consider aggregates - Sex and Age
    aux = st.groupby(['sitecode','race4'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['sex']='All'
    aux['age']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)

    #Consider aggregates - Race
    aux = st.groupby(['sitecode','sex','age'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['race4']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)

    #Consider aggregates
    aux = st.groupby(['sitecode','sex','race4'],as_index=False)[['weight','Truth','Estimate']].sum()
    aux['age']='All'
    aux[est] = aux['Estimate']/aux['weight']
    aux['T.Proportion'] = aux['Truth']/aux['weight']

    st = pd.concat([st,aux],axis=0)
    
    return st

r'''
#Sex predictions
for x in pd.unique(dl['sex']):
    dll = dl[dl['sex']==x]
    #Sex-Race
    for r in pd.unique(dl['race4']):
        dl3 = dll[dll['race4']==r]
        X = dl3[dl3.columns[~dl3.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
        X = X[['age']]
        y = dl3['LGB_id']
        w = dl3['weight']
        ohe = OneHotEncoder(dtype=bool,sparse_output=False)
        s_X = ohe.fit_transform(X)
        X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
        for state in pd.unique(dl['sitecode']):
            dl.loc[(dl['sitecode']==state)&(dl['race4']==r)&(dl['sex']==x),'Sex-Race'] = gen_loo_preds_for_state(state, X, y, dl3['sitecode'])
    #Sex-Age
    for a in pd.unique(dl['age']):
        dl3 = dll[dll['age']==a]
        X = dl3[dl3.columns[~dl3.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
        X = X[['race4']]
        y = dl3['LGB_id']
        w = dl3['weight']
        ohe = OneHotEncoder(dtype=bool,sparse_output=False)
        s_X = ohe.fit_transform(X)
        X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
        for state in pd.unique(dl['sitecode']):
            dl.loc[(dl['sitecode']==state)&(dl['age']==a)&(dl['sex']==x),'Sex-Age'] = gen_loo_preds_for_state(state, X, y, dl3['sitecode'])
    X = dll[dll.columns[~dll.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
    X = X[['age','race4']]
    y = dll['LGB_id']
    w = dll['weight']
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X)
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    for state in pd.unique(dl['sitecode']):
        dl.loc[(dl['sitecode']==state)&(dl['sex']==x),'Sex'] = gen_loo_preds_for_state(state, X, y, dll['sitecode'])

#Race predictions
for x in pd.unique(dl['race4']):
    dll = dl[dl['race4']==x]
    #Race-Age
    for a in pd.unique(dl['age']):
        dl3 = dll[dll['age']==a]
        X = dl3[dl3.columns[~dl3.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
        X = X[['sex']]
        y = dl3['LGB_id']
        w = dl3['weight']
        ohe = OneHotEncoder(dtype=bool,sparse_output=False)
        s_X = ohe.fit_transform(X)
        X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
        for state in pd.unique(dl['sitecode']):
            dl.loc[(dl['sitecode']==state)&(dl['race4']==x)&(dl['age']==a),'Race-Age'] = gen_loo_preds_for_state(state, X, y, dl3['sitecode'])
    X = dll[dll.columns[~dll.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
    X = X[['age','sex']]
    y = dll['LGB_id']
    w = dll['weight']
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X)
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    for state in pd.unique(dl['sitecode']):
        dl.loc[(dl['sitecode']==state)&(dl['race4']==x),'Race'] = gen_loo_preds_for_state(state, X, y, dll['sitecode'])

#Age predictions
for x in pd.unique(dl['age']):
    dll = dl[dl['age']==x]
    X = dll[dll.columns[~dll.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
    X = X[['race4','sex']]
    y = dll['LGB_id']
    w = dll['weight']
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X)
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    for state in pd.unique(dl['sitecode']):
        dl.loc[(dl['sitecode']==state)&(dl['age']==x),'Age'] = gen_loo_preds_for_state(state, X, y, dll['sitecode'])

r'''

dl['S.E.'] = (dl['Truth']-dl['Estimate'])**2
#dl[['LGB_id','General','Sex','Race','Age','Sex-Race','Sex-Age','Race-Age']] = dl[['LGB_id','General','Sex','Race','Age','Sex-Race','Sex-Age','Race-Age']].multiply(dl['weight'],axis=0)
dl[['LGB_id','General']] = dl[['LGB_id','General']].multiply(dl['weight'],axis=0)
#dl.groupby(['sitecode','sex','race4','age'],as_index=False)[['weight','S.E.']].sum()

#dt = dl.groupby(['sitecode'],as_index=False)[['weight','LGB_id','General','Sex','Race','Age','Sex-Race','Sex-Age','Race-Age']].sum()
#dt = dl.groupby(['sitecode'],as_index=False)[['weight','LGB_id','General']].sum()
dt = dl.groupby(['sitecode','sex'],as_index=False)[['weight','LGB_id','General']].sum()
#dt = dl.groupby(['sitecode','race4'],as_index=False)[['weight','LGB_id','General']].sum()
#dt = dl.groupby(['sitecode','age'],as_index=False)[['weight','LGB_id','General']].sum()
#dt = dl.groupby(['sitecode','sex','race4'],as_index=False)[['weight','LGB_id','General']].sum()
#dt = dl.groupby(['sitecode','sex','age'],as_index=False)[['weight','LGB_id','General']].sum()
#dt = dl.groupby(['sitecode','race4','age'],as_index=False)[['weight','LGB_id','General']].sum()
#dt = dl.groupby(['sitecode','sex','race4','age'],as_index=False)[['weight','LGB_id','General']].sum()

dt.iloc[:,2:] = dt.iloc[:,2:].div(dt['weight'],axis=0)
#dt.iloc[:,3:] = dt.iloc[:,3:].div(dt['weight'],axis=0)
#dt.iloc[:,4:] = dt.iloc[:,4:].div(dt['weight'],axis=0)
#dt.iloc[:,5:] = dt.iloc[:,5:].div(dt['weight'],axis=0)

#dt.columns = ['State', 'Population', 'Truth', 'General', 'SexP', 'RaceP', 'AgeP',
#       'Sex-RaceP', 'Sex-AgeP', 'Race-AgeP']
dt.columns = ['State', 'Sex','Population', 'Truth', 'General']
#dt.columns = ['State', 'Sex','Age', 'Population', 'Truth', 'General']
#dt.columns = ['State', 'Sex','Race', 'Population', 'Truth', 'General']
#dt.columns = ['State', 'Race', 'Age', 'Population', 'Truth', 'General']
#dt.columns = ['State', 'Sex','Race', 'Age', 'Population', 'Truth', 'General']

#dt['Sex'] = 'All'
dt['Race'] = 'All'
dt['Age'] = 'All'
#dt.to_csv(ROOT_DIR+r'output/logit_iccs.csv')
dt.to_csv(ROOT_DIR+r'output/logit_iccs_sex.csv')
#dt.to_csv(ROOT_DIR+r'output/logit_iccs_race.csv')
#dt.to_csv(ROOT_DIR+r'output/logit_iccs_age.csv')
#dt.to_csv(ROOT_DIR+r'output/logit_iccs_sex_age.csv')
#dt.to_csv(ROOT_DIR+r'output/logit_iccs_race_age.csv')
#dt.to_csv(ROOT_DIR+r'output/logit_iccs_all.csv')