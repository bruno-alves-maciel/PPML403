# -*- coding: utf-8 -*-
"""
Created on Tue Oct 31 12:28:14 2023

@author: ba493
"""

#import saspy
import pandas as pd
import numpy as np
#import zipfile as zf
import os
import pyodbc
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from scipy.stats import t
from pingouin import intraclass_corr
import matplotlib.pyplot as plt
from random import choice

ROOT_DIR = os.getcwd() + r'/../'

r'''
SEARCH_DIR = r'C:\Users\ba493\OneDrive - Yale University\YRBS\raw_data_2021/'

def access_import(zl,table, dl = pd.DataFrame()):

    # set up some constants
    MDB = SEARCH_DIR+zl
    DRV = '{Microsoft Access Driver (*.mdb, *.accdb)}'
    PWD = 'pw'
    
    # connect to db
    con = pyodbc.connect('DRIVER={};DBQ={};PWD={}'.format(DRV,MDB,PWD))
    df = pd.read_sql_query('select * from '+table,con)
    con.close()
    if len(dl) > 0:
        return pd.concat([dl,df],axis=0)
    return df

for x in pd.unique(iccs['Sex']):
    for r in pd.unique(iccs['Race']):
        for a in pd.unique(iccs['Age']):
            print(x,r,a,intraclass_corr(iccs.loc[(iccs['Sex']==x) & (iccs['Race']==r) & (iccs['Age']==a),:], targets='State',raters='Estimate',ratings='Benchmark').iloc[5,2])
    

dt = pd.DataFrame()

for subdir, dirs, files in os.walk(SEARCH_DIR):
    for file in files:
        print(os.path.join(subdir, file))
        dt = access_import(file,file[:4]+r'Q',dt)
      
print('a')
['q65','sexid','sexid2','qsunburn','qwater','qcurrentopioid','qparentalmonitoring','qmusclestrength','qhallucdrug']

r'''

def gen_loo_preds_for_state(state:str,
                            X: pd.DataFrame,
                            y: pd.Series(),
                            dt: pd.Series()):
    # Filter data to leave out the state we are going to make LOO predictions for.
      # This ensures no data from this state is used for training the model.
      #Try MD, sex==2
      
      
      X_filtered = X[dt.values != state]
      Y_filtered = y[dt.values != state]
      
      if len(X_filtered) == 0:
          return len(X[dt.values == state])*[0]
      
#      clf = RandomForestClassifier(n_estimators=90,max_depth=14,min_samples_split=10,max_features=round(len(X_filtered.columns)/3),n_jobs=-1, random_state = 13, verbose=0)
      clf = RandomForestClassifier(n_estimators=150,max_depth=14,min_samples_split=15,max_features=round(len(X_filtered.columns)/3),n_jobs=-1, random_state = 13, verbose=1)
    
      clf.fit(X_filtered,Y_filtered)
      y_p = clf.predict_proba(X[dt.values == state])
      # Get feature importances
      feature_importances = clf.feature_importances_
      p_importances = permutation_importance(clf, X, y, n_repeats=10, random_state=42)
      p_importances = p_importances.importances_mean
      
      if len(y_p) <= 1: return [0]
      try: y_p = [x[1] for x in y_p]
      except: return len(X[dt.values == state])*[0]
      del(clf,X,y,dt,X_filtered,Y_filtered)
      return y_p, [feature_importances,p_importances]

def visualize_importances(feature_importances: pd.DataFrame()):
    # Visualize feature importances
    features = feature_importances.index
    indices = range(len(features))
    plt.bar(indices, feature_importances)
    plt.xticks(indices, features, rotation='vertical')
    plt.xlabel('Feature')
    plt.ylabel('Importance')
    plt.title('Feature Importances')
    plt.show()    

def evaluate_loo_preds(dl: pd.DataFrame(), year: int):
    dl['Residual'] = dl['Truth'] - dl['Prediction']
    mu = []
    std=[]
    lb=[]
    ub=[]
    for s in pd.unique(dl['State']):
        mu.append(dl.loc[dl['State']!=s,'Residual'].mean())
        std.append(dl.loc[dl['State']!=s,'Residual'].std())
        ci = t.interval(.95, scale=std[-1],loc=mu[-1], df = len(pd.unique(dl['State']))-1)
        lb.append(ci[0])
        ub.append(ci[1])
    dl['Mu'] = mu
    dl['LB'] = lb
    dl['UB'] = ub
    del(year,mu,std,lb,ub)
    return dl


ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']
#['AK','CA','WY'] do not have 2021 data available, but do have older YRBS
#AL, GA was not found; SC asks 64, but not significative; ID, LA, MT, SD, TN did not have the question.
#CO has an YRBS equivalent with Q64 (https://bouldercounty.gov/families/youth/results/)
#quest={'q64_4.0':'sex with m and f', 'q25_1.0':'feeling hopeless','q25_2.0':'not feeling hopeless','q2_1.0':'female','q26_2.0':'not considering suicide','q26_1.0':'considering suicide','q_64_3.0':'sex with m only','q2_2.0':'male', 'q64_2.0':'sex with f only', 'q64_1.0':'no sex ever'}

r'''
df = pd.read_csv(ROOT_DIR+ r'output/2021_only.csv',index_col=0)
df = df[~df['sitecode'].isin(targets)]


df = df[ss_vars]
df.reset_index(drop=True,inplace=True)
df.to_csv(ROOT_DIR+r'output/2021_reduced.csv')
del(ss_vars)
r'''
r'''

q66_dt = pd.read_csv(ROOT_DIR+r'output/2021_reduced.csv',index_col=0)

q66_dt['LGB_id'] = 0
q66_dt.loc[q66_dt['q65'].isin([2,3]),'LGB_id']=1
        
dr = [len(pd.unique(q66_dt[c]))==1 for c in q66_dt.columns]
q66_dt.drop(q66_dt.columns[dr],axis=1,inplace=True)

w_miss = q66_dt.columns[q66_dt.isna().sum()>0]
w_miss = q66_dt[w_miss].copy()
for c in w_miss.columns:
    w_miss.loc[~w_miss[c].isna(),c] = 0
w_miss.fillna(1,inplace=True)
w_miss.columns = [c+'_is_missing' for c in w_miss.columns.to_list()]
for c in q66_dt.columns:
    q66_dt[c].fillna(q66_dt[c].mode()[0],inplace=True)
q66_dt = pd.concat([q66_dt,w_miss],axis=1)
del(w_miss)
    
q66_dt.reset_index(drop=True,inplace=True)
q66_dt.to_csv(ROOT_DIR+r'output/temp21.csv')

r'''
#r'''
#only 19 questions remain if remove the ones with states missing: 14, 24, 28, 47, 65, 77, 78
'''     ['sitecode', 'age_is_missing', 'sex_is_missing', 'grade_is_missing',
           'race4_is_missing', 'race7_is_missing', 'stheight_is_missing',
           'stweight_is_missing', 'bmi_is_missing', 'bmipct_is_missing',
           'qnobese_is_missing', 'qnowt_is_missing', 'q14_is_missing',
           'q24_is_missing', 'q28_is_missing', 'q47_is_missing', 'q65_is_missing',
           'q77_is_missing', 'q78_is_missing']'''

dl = pd.read_csv(ROOT_DIR+r'output/temp21.csv',index_col=0)

#dl=q66_dt.copy()
col = dl.columns[~dl.applymap(type).eq(str).any()]

col = [c for c in col if (dl[c]%1).sum()!=0]

dl['Sex'] = 0
dl['Age'] = 0
dl['Race'] = 0
dl['Sex-Race'] = 0
dl['Sex-Age'] = 0
dl['Race-Age'] = 0
dl['General']=0

for c in col:
    dl[c] = pd.to_numeric(dl[c])
    
def simplify_data(dll: pd.DataFrame(), importances:pd.DataFrame() = pd.read_csv(ROOT_DIR+r'output/importances.csv',index_col=0),
                  n:int = 40, trim: bool = False):
    r'''
    top_imp = importances.sum()
    top_imp = top_imp.sort_values(ascending=False)
    #visualize_importances(top_imp[:20])

    ti = pd.DataFrame(top_imp).reset_index()
    ti.columns = ['Name','Importance']

    im = ti[ti['Name'].str.find('_missing_')>0]
    try:
        im['S.Name'] = im['Name'].str.split(pat='_missing_',expand=True).iloc[:,0]
        ti.drop(ti[ti['Name'].str.find('_missing_')>0].index,axis=0,inplace=True)
    except:
        im['S.Name'] = im['Name']
        ti['S.Name'] = ti['Name']
        
    ti['S.Name'] = ti['Name'].str.split(pat='_',expand=True).iloc[:,0]
    ti = pd.concat([ti,im],axis=0)
    ti = ti.groupby(['S.Name'],as_index=False)['Importance'].sum()
    ti.sort_values(by='Importance',ascending=False,inplace=True)
    ti.index = ti['S.Name']
    ti.drop(['S.Name'],axis=1,inplace=True)
    cols = ti[-n:].index
    cols = [c+'_missing' if c[-3:]=='_is' else c for c in cols]
    remain = [c for c in dll.columns if c not in cols]
    %'''
    remain = dll.columns
    
    #n = dll.groupby(['sitecode'],as_index=False)['weight'].count().min()
    if trim:
        dt = pd.DataFrame()
        for state in pd.unique(dll['sitecode']):
            dt = pd.concat([dt,dll[dll['sitecode']==state].sample(483)])
    else: dt = dll.copy()
    
    return dt[remain]

dl = simplify_data(dl)
#dl = simplify_data(dl,pd.read_csv(ROOT_DIR+r'output/importances2.csv',index_col=0))
#dl = simplify_data(dl,pd.read_csv(ROOT_DIR+r'output/importances3.csv',index_col=0))
#dl = simplify_data(dl,pd.read_csv(ROOT_DIR+r'output/importances4.csv',index_col=0))
#dl = simplify_data(dl,pd.read_csv(ROOT_DIR+r'output/importances5.csv',index_col=0), n = 15)

r'''
def test_hype(X: pd.DataFrame, y: pd.Series(), dt: pd.Series()):
    
    # Define the parameter grid
    param_dist = {
        'n_estimators': [50, 100, 150, 200],
        'max_depth': [10, 12, 14, 16],
        'min_samples_split': [2, 5, 10, 15],
        'max_features': [round(len(X.columns)/4), round(len(X.columns)/3), round(len(X.columns)/2)],
        'bootstrap': [True, False]
    }
    
    error = 10e10
    best_param = {'n_estimators': 0,
    'max_depth': 0,
    'min_samples_split': 0,
    'max_features': 0,
    'bootstrap': 0}
    for i in range(100):
        n_est = choice(param_dist['n_estimators'])
        max_d = choice(param_dist['max_depth'])
        min_ss = choice(param_dist['min_samples_split'])
        max_f = choice(param_dist['max_features'])
        boot= choice(param_dist['bootstrap'])
        cur_err = 0
        for state in pd.unique(dt):
            X_filtered = X[dt.values != state]
            Y_filtered = y[dt.values != state]
            
            if len(X_filtered) == 0:
                next
            
            #do the search
            clf = RandomForestClassifier(n_estimators = n_est, max_depth = max_d, min_samples_split = min_ss, 
                                         max_features=max_f, bootstrap=boot, n_jobs=-1, random_state = 13, verbose=2)
            clf.fit(X_filtered,Y_filtered)
            y_p = clf.predict_proba(X[dt.values == state])
            
            if len(y_p) <= 1: next
            try: y_p = [x[1] for x in y_p]
            except: next
            y_te = y[dt.values == state]
            acc = pd.DataFrame((y_te.values-y_p)**2)
            cur_err = cur_err + acc.sum()
        try:
            if cur_err[0] < error:
                error = cur_err[0]
                best_param['n_estimators'] = n_est
                best_param['max_depth'] = max_d
                best_param['min_samples_split'] = min_ss
                best_param['max_features'] = max_f
                best_param['bootstrap'] = boot
                print(best_param, error)
        except:
            print('A')        
        
    print(error)
    
    
    del(clf,X,y,dt,X_filtered,Y_filtered)
    return y_p

'''

#{'n_estimators': 150, 'max_depth': 14, 'min_samples_split': 15, 'max_features': 232, 'bootstrap': True}


dt = pd.DataFrame()
#X = dl[dl.columns[~dl.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2','General','Sex', 'Age', 'Race','Sex-Race','Sex-Age','Race-Age'],axis=1)
X = dl[dl.columns[~dl.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2'],axis=1)
y = dl['LGB_id']
w = dl['weight']

cont_X = dl[col[1:]]
ohe = OneHotEncoder(dtype=bool,sparse_output=False)
s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)

#test_hype(X,y,dl['sitecode'])


importances=[]
p_importances = []
for state in pd.unique(dl['sitecode']):
    if len(dl[(dl['sitecode']==state)]) > 0:
        dl.loc[(dl['sitecode']==state),'General'],imp = gen_loo_preds_for_state(state, X, y, dl['sitecode'])
        importances.append(imp[0])
        p_importances.append(imp[1])

dl.to_csv(ROOT_DIR+r'output/partial.csv')

importances = pd.DataFrame(importances)
importances.index = pd.unique(dl['sitecode'])
importances.columns = X.columns
importances.drop(['General','Sex', 'Age', 'Race','Sex-Race','Sex-Age','Race-Age'],axis=1,inplace=True)
importances.drop(['General_0','Sex_0', 'Age_0', 'Race_0','Sex-Race_0','Sex-Age_0','Race-Age_0'],axis=1,inplace=True)

top_imp = importances.sum()
top_imp = top_imp.sort_values(ascending=False)
visualize_importances(top_imp[:20])

ti = pd.DataFrame(top_imp).reset_index()
ti.columns = ['Name','Importance']

im = ti[ti['Name'].str.find('_missing_')>0]
im['S.Name'] = im['Name'].str.split(pat='_missing_',expand=True).iloc[:,0]
ti.drop(ti[ti['Name'].str.find('_missing_')>0].index,axis=0,inplace=True)

ti['S.Name'] = ti['Name'].str.split(pat='_',expand=True).iloc[:,0]
ti = pd.concat([ti,im],axis=0)
ti = ti.groupby(['S.Name'],as_index=False)['Importance'].sum()
ti.sort_values(by='Importance',ascending=False,inplace=True)
ti.index = ti['S.Name']
ti.drop(['S.Name'],axis=1,inplace=True)
cols = ti[-40:].index
cols = [c+'_missing' if c[-3:]=='_is' else c for c in cols]
remain = [c for c in dl.columns if c not in cols]

r'''
dl2 = dl[remain]
dl3 = pd.DataFrame()
n = dl2.groupby(['sitecode'],as_index=True)['weight'].count().min()
for s in pd.unique(dl2['sitecode']):
    dl3 = pd.concat([dl3,dl2[dl2['sitecode']==s].sample(n)],axis=0)
r'''

dl2 = dl[remain].drop(['General','sexpart','sexpart2'],axis=1)
X = dl2[dl2.columns[~dl2.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2','General','Sex', 'Age', 'Race','Sex-Race','Sex-Age','Race-Age'],axis=1)
y = dl2['LGB_id']
w = dl2['weight']

cont_X = dl2['weight']
ohe = OneHotEncoder(dtype=bool,sparse_output=False)
s_X = ohe.fit_transform(X)
X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
importances=[]
p_importances = []
for state in pd.unique(dl2['sitecode']):
    if len(dl2[(dl2['sitecode']==state)]) > 0:
        dl2.loc[(dl2['sitecode']==state),'General'],imp = gen_loo_preds_for_state(state, X, y, dl2['sitecode'])
        importances.append(imp[0])
        p_importances.append(imp[1])
    

r'''

for x in pd.unique(dl['q2']):       #Sex
    dl_x = dl[dl['q2']==x]
    X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing'],axis=1)
    y = dl_x['LGB_id']
    w = dl_x['weight']

    cont_X = dl_x[col[1:]]
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
    for state in pd.unique(dl_x['site']):
        if len(dl[(dl['q2']==x)&(dl['site']==state)]) > 0: dl.loc[(dl['q2']==x)&(dl['site']==state),'Sex'] = gen_loo_preds_for_state(state, X, y, dl_x['site'])
        for r in pd.unique(dl['raceeth']):
            c = [col for col in X.columns if 'raceeth' in col]
            if len(dl[(dl['q2']==x)&(dl['site']==state) &(dl['raceeth']==r)])>0: dl.loc[(dl['q2']==x)&(dl['site']==state) &(dl['raceeth']==r),'Sex-Race'] = gen_loo_preds_for_state(state, X[(dl_x['raceeth']==r).values].drop(c,axis=1), y[dl_x['raceeth']==r], dl_x.loc[dl_x['raceeth']==r,'site'])
        for a in pd.unique(dl['q1']):
            c = [col for col in X.columns if col[:3]=='q1']
            if len(dl[(dl['q2']==x)&(dl['site']==state) &(dl['q1']==a)])>0: dl.loc[(dl['q2']==x)&(dl['site']==state) &(dl['q1']==a),'Sex-Age'] = gen_loo_preds_for_state(state, X[(dl_x['q1']==a).values].drop(c,axis=1), y[dl_x['q1']==a], dl_x.loc[dl_x['q1']==a,'site'])
dl.to_csv(ROOT_DIR+r'output/partial.csv')
r'''
r'''

dl = pd.read_csv(ROOT_DIR+r'output/partial.csv', index_col=0)

col = dl.columns[~dl.applymap(type).eq(str).any()]
col = [c for c in col if (dl[c]%1).sum()!=0]

for r in pd.unique(dl['raceeth']):
    dl_x = dl[dl['raceeth']==r]
    X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing'],axis=1)
    y = dl_x['LGB_id']
    w = dl_x['weight']

    cont_X = dl_x[col[1:]]
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
    for state in pd.unique(dl_x['site']):
        if len(dl[(dl['raceeth']==r)&(dl['site']==state)]) > 0: dl.loc[(dl['raceeth']==r)&(dl['site']==state),'Race'] = gen_loo_preds_for_state(state, X, y, dl_x['site'])
        for a in pd.unique(dl['q1']):
            c = [col for col in X.columns if col[:3]=='q1']
            if len(dl[(dl['raceeth']==r)&(dl['site']==state) &(dl['q1']==a)])>0:
                try: dl.loc[(dl['raceeth']==r)&(dl['site']==state) &(dl['q1']==a),'Race-Age'] = gen_loo_preds_for_state(state, X[(dl_x['q1']==a).values].drop(c,axis=1), y[dl_x['q1']==a], dl_x.loc[dl_x['q1']==a,'site'])
                except:
                    print('A')
dl.to_csv(ROOT_DIR+r'output/partial.csv')

for a in pd.unique(dl['q1']):
    dl_x = dl[dl['q1']==a]
    X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing'],axis=1)
    y = dl_x['LGB_id']
    w = dl_x['weight']

    cont_X = dl_x[col[1:]]
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
    for state in pd.unique(dl_x['site']):
        if len(dl[(dl['q1']==a)&(dl['site']==state)]) > 0: dl.loc[(dl['q1']==a)&(dl['site']==state),'Age'] = gen_loo_preds_for_state(state, X, y, dl_x['site'])

dl.to_csv(ROOT_DIR+r'output/partial.csv')

    

'''
#'''
dl = pd.read_csv(ROOT_DIR+r'output/partial.csv',index_col=0)
dl['W.T'] = dl['LGB_id']*dl['weight']
est = ['General','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age']
for c in est: dl.loc[:,c] = dl[c]*dl['weight']
dim = ['sitecode','sex','age','race4']

st_total = pd.DataFrame(columns = dim+est+['W.T','Population'])

#General
for d in dim:
    st = dl.groupby([d],as_index=False)[est+['W.T']].sum()
    aux = dl.groupby([d],as_index=False)['weight'].sum()
    for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
    st['Population'] = dl.groupby([d],as_index=False)[d].count()[d]
    st_all = st.copy()
    st_total = pd.concat([st_total,st_all],axis=0)
    dim1 = [d1 for d1 in dim if dim.index(d1) > dim.index(d)]
    for d1 in dim1:
        st = dl.groupby([d,d1],as_index=False)[est+['W.T']].sum()
        aux = dl.groupby([d,d1],as_index=False)['weight'].sum()
        for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
        st['Population'] = dl.groupby([d,d1],as_index=False)['weight'].count()['weight']
        st_total = pd.concat([st_total,st],axis=0)
        dim2 = [d2 for d2 in dim if dim.index(d2)>dim.index(d1)]
        for d2 in dim2:
            st = dl.groupby([d,d1,d2],as_index=False)[est+['W.T']].sum()
            aux = dl.groupby([d,d1,d2],as_index=False)['weight'].sum()
            st['Population'] = dl.groupby([d,d1,d2],as_index=False)['weight'].count()['weight']
            for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
            st_total = pd.concat([st_total,st],axis=0)
            dim3 = [d3 for d3 in dim if dim.index(d3)>dim.index(d2)]
            for d3 in dim3:
                st = dl.groupby([d,d1,d2,d3],as_index=False)[est+['W.T']].sum()
                aux = dl.groupby([d,d1,d2,d3],as_index=False)['weight'].sum()
                st['Population'] = dl.groupby([d,d1,d2,d3],as_index=False)['weight'].count()['weight']
                for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
                st_total = pd.concat([st_total,st],axis=0)
        
st_total = st_total.fillna('All')
st_total.reset_index(drop=True,inplace=True)
st_total.to_csv(ROOT_DIR+r'output/st_total.csv')
r'''

#Sex
st = dl.groupby(['site','q2'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['site','q2'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['site','q2'],as_index=False)['weight'].count()['weight']
st_sex = st.copy()

#Race
st = dl.groupby(['site','raceeth'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['site','raceeth'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['site','raceeth'],as_index=False)['weight'].count()['weight']
st_race = st.copy()

#Age
st = dl.groupby(['site','q1'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['site','q1'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['site','q1'],as_index=False)['weight'].count()['weight']
st_age = st.copy()

#Sex-Race
st = dl.groupby(['site','q2','raceeth'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['site','q2','raceeth'],as_index=False)['weight'].sum()
st['Population'] = dl.groupby(['site','q2','raceeth'],as_index=False)['weight'].count()['weight']
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']

st_sex_race = st.copy()

#Sex-Age
st = dl.groupby(['site','q2','q1'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['site','q2','q1'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['site','q2','q1'],as_index=False)['weight'].count()['weight']
st_sex_age = st.copy()

#Race-Age
st = dl.groupby(['site','raceeth','q1'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['site','raceeth','q1'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['site','raceeth','q1'],as_index=False)['weight'].count()['weight']
st_race_age = st.copy()

st = pd.concat([st_all,st_sex,st_race,st_age,st_sex_race,st_sex_age,st_race_age],axis=0)
st_total = st.fillna('All')
st_total.reset_index(drop=True,inplace=True)
r'''
r'''
def rake(dl:pd.DataFrame(),cols, dt:pd.DataFrame() = pd.DataFrame()):
    rk = dt[dt['year']==2]
    rk.reset_index(drop=True,inplace=True)
    for c in cols: rk.loc[:,c] = rk[c]*rk['Population']
    tot = rk['Population'][0]
    
    #m = rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']=='All'),['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].sum()
    
    #Sex
    st = dl.groupby(['q2'],as_index=False)[dl.columns[-7:]].sum()
    aux = dl.groupby(['q2'],as_index=False)['weight'].sum()
    for c in st.columns[-7:]: st.loc[:,c] = st[c]/aux['weight']
    st['Population'] = dl.groupby(['q2'],as_index=False)['site'].count()['site']
    st = st['W.Sex']*st['Population']
    ##Female = 83909
    den = st[0]
    num = rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']==1)&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()['W.Sex'].sum()
    m=num/den
    aux = rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']==1)&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    aux.loc[:,'W.T':] = aux.loc[:,'W.T':]*m
    
    den = rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']!='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    num = rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']]
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['site']
    
    aux = rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']!='All'),cols]
    aux['site']=rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']!='All'),'site']
    aux.reset_index(drop=True,inplace=True)
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Sex'].values
    
    #Race
    num = aux.copy()
    den = rk.loc[(rk['q1']=='All')&(rk['raceeth']!='All')&(rk['q2']=='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['site']
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Race'].values
    
    #Age
    num = aux.copy()
    den = rk.loc[(rk['q1']!='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['site']
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Age'].values
    
    #Sex-Race
    num = aux.copy()
    den = rk.loc[(rk['q1']=='All')&(rk['raceeth']!='All')&(rk['q2']!='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['site']
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Sex-Race'].values
    
    #Sex-Age
    num = aux
    den = rk.loc[(rk['q1']!='All')&(rk['raceeth']=='All')&(rk['q2']!='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['site']
    for c in cols: aux.loc[:,c] = aux[c].values*m['W.Sex-Age'].values
    
    #Race-Age
    num = aux
    den = rk.loc[(rk['q1']!='All')&(rk['raceeth']!='All')&(rk['q2']=='All')&(rk['site']!='All'),['site','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['site'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['site']
    for c in cols: aux.loc[:,c] = aux[c].values*m['W.Race-Age'].values
    
    
    rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']!='All'),'W.Sex'].sum()
    rk.loc[(rk['q1']=='All')&(rk['raceeth']=='All')&(rk['q2']=='All')&(rk['site']!='All'),['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].sum()
    return rk

#r'''
cols = st_total.columns[1:-5]
res = st_total.copy()
for c in cols: res.loc[:,c] = res['W.T']-res[c]

res.reset_index(drop=True,inplace=True)
#r'''
#r'''
mu = res.copy()
std = res.copy()
ub = res.copy()
lb = res.copy()
#'''
#r'''

st_total.reset_index(drop=True,inplace=True)
icc = st_total.drop(['site'],axis=1).groupby(['q2','raceeth','q1'],as_index=False).mean()
icc.loc[:,cols] = 0
aux=st_total.copy()
aux['Type']='Estimate'
aux2 = aux.copy()
aux2['Type'] = 'Truth'
for c in cols: aux2.loc[:,c] = aux2['W.T']
aux = pd.concat([aux,aux2],axis=0)
    
for x in pd.unique(icc['q2']):
    for r in pd.unique(icc['raceeth']):
        for a in pd.unique(icc['q1']):
            mask = (res['q2']==x) & (res['raceeth']==r) & (res['q1']==a)
            r'''
r'''
            for s in pd.unique(res.loc[mask,'site']):
                for c in cols: mu.loc[mask & (res['site']==s),c] = res.loc[mask & (res['site']!=s),c].mean()
                for c in cols: std.loc[mask & (res['site']==s),c] = res.loc[mask & (res['site']!=s),c].std()
                
                for c in cols:
                    ci = t.interval(.95, scale=std.loc[mask & (std['site']==s),c],loc=mu.loc[mask & (mu['site']==s),c], df = len(pd.unique(res.loc[mask & (res['site']!=s),'site']))-1)
                    lb.loc[mask & (lb['site']==s),c] = st_total.loc[mask & (st_total['site']==s),c]+ci[0]
                    ub.loc[mask & (ub['site']==s),c] = st_total.loc[mask & (st_total['site']==s),c]+ci[1]
            '''
'''
            mask = (icc['q2']==x) & (icc['raceeth']==r) & (icc['q1']==a)
            for c in cols:
                if len(aux.loc[(aux['q2']==x) & (aux['raceeth']==r) & (aux['q1']==a),:]) > 5:
                       icc.loc[mask,c] = intraclass_corr(aux.loc[(aux['q2']==x) & (aux['raceeth']==r) & (aux['q1']==a),:], targets='site',raters='Type',ratings=c).iloc[5,2]


icc.to_csv(ROOT_DIR+r'output/icc.csv')
mu.to_csv(ROOT_DIR+r'output/mu.csv')
std.to_csv(ROOT_DIR+r'output/std.csv')
ub.to_csv(ROOT_DIR+r'output/ub.csv')
lb.to_csv(ROOT_DIR+r'output/lb.csv')
st_total.reset_index(drop=True,inplace=True)
st_total.to_csv(ROOT_DIR+r'output/st_total.csv')
#r'''
#r'''
st_total = pd.read_csv(ROOT_DIR+r'output/st_total.csv',index_col=0)
mu = pd.read_csv(ROOT_DIR+r'output/mu.csv',index_col=0)
std = pd.read_csv(ROOT_DIR+r'output/std.csv',index_col=0)
ub = pd.read_csv(ROOT_DIR+r'output/ub.csv',index_col=0)
lb = pd.read_csv(ROOT_DIR+r'output/lb.csv',index_col=0)  
icc = pd.read_csv(ROOT_DIR+r'output/icc.csv',index_col=0)

#icc.rename({'q2':'Sex','q1':'Age','raceeth':'Race'},axis=1,inplace=True)
st_total.fillna('All',inplace=True)

sex_dic = {1:'Female', 2:'Male','All':'All'}
age_dic = {1:'12y', 2:'13y',3:'14y',4:'15y',5:'16y',6:'17y',7:'18y','All':'All'}
race_dic = {1:r'Indian/Alaska',2:r'Asian',3:r'Black',4:r'Hawaiian/PI',5:r'White',6:r'Latino',7:r'Multiple-Hispanic',8:'Multiple-Not Hispanic',9:'Missing',11:'Other','All':'All'}    

def all_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['q2','raceeth','q1'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age', 'q2','q1','raceeth']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['q2']):
        #if s!='All': s=int(float(s))
        for r in pd.unique(dl.loc[dl['q2']==s,'raceeth']):
            #if r!='All': r=int(float(r))
            for a in pd.unique(dl.loc[(dl['q2']==s) & (dl['raceeth']==r),'q1']):
                #if a!='All': a=int(float(a))
                dt = dl[(dl['q2']==s) & (dl['q1']==a) & (dl['raceeth']==r) & (dl['W.T']>0)]
                if len(dt)==0:continue
                #dt = dt[dt['Proportion']<.35]
                colors = {'2017, No Q65':'Red', 'Naive':'Green', '2017, Use Q65':'Blue', 'NN':'Blue','Spec-RF':'Pink', 'Spec-Naive':'Gray', 'Spec-NN':'Black'}
                #Print actual graph
                redo=True
                while(redo):
                    fig, ax = plt.subplots()
                    fig.set_size_inches(8,8)
                    ax.set_xlabel('Real proportions',fontsize=16)
                    ax.set_ylabel(y_lab,fontsize=16)
                    pop=0
                    
                    #for e in ['General','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age']:

                    redo = False
                    for e in ['General','Sex','Age', 'Race']:
                        if len(icc.loc[(icc['q1']==a)&(icc['raceeth']==r) & (icc['q2']==s),e])==0: continue
                        dat = dt.drop(['q1','q2','raceeth'],axis=1).groupby('site').median()
                        pop = dat['Population'].median()
                        if (dat['W.T'] > axis_lim[1]).sum() > 1:
                            axis_lim[1] = max(dat['W.T'])*1.05
                            redo = True
                            plt.close()
                            break
                        if (dat[e] > axis_lim[1]).sum() > 1:
                            axis_lim[1] = max(dat[e])*1.05
                            redo = True
                            plt.close()
                            break
                        z = np.polyfit(dat['W.T'], dat[e], 1)
                        p = np.poly1d(z)
                        #icc_u = calculate_icc(dat)[0][0]
                        plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['q1']==a)&(icc['raceeth']==r) & (icc['q2']==s),e].values[0],3)))
                        for i, txt in enumerate(dat.index):
                            ax.annotate(txt, (dat['W.T'][i], dat[e][i]))
                        #ax.annotate(dat.index,(dat['Truth'],dat['Proportion']))
                        plt.plot(axis_lim, p(axis_lim), linestyle=(0,(5,5)))
                
                plt.plot(np.linspace(axis_lim[0],axis_lim[1],34), np.linspace(axis_lim[0],axis_lim[1],34), color = 'gray',linestyle='solid')
                ax.legend(loc="upper left",fontsize=14)
                ax.set_xlim(axis_lim)
                ax.set_ylim(axis_lim)
                if s!='All': s=int(float(s))
                if r!='All': r=int(float(r))
                if a!='All': a=int(float(a))
                ax.set_title('Predicted proportions of LGB individuals \n by real proportions \nSex = '+sex_dic[s]+'   Age = '+age_dic[a]+'   Race = '+race_dic[r]+'  # = '+str(int(pop)), fontsize=20)
                
                fig.savefig(path+ r'Det-Sex='+str(s)+'-Age='+str(a)+'-Race='+str(r)+'.png')
                plt.close()
                axis_lim=axis_limit.copy()
                
def sex_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['q2','raceeth','q1'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Sex','Sex-Race', 'Sex-Age', 'q2','q1','raceeth']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['q2']):
        #if s!='All': s=int(float(s))
        dt = dl[(dl['q2']==s) & (dl['W.T']>0)&(dl['q1']=='All')&(dl['raceeth']=='All')]
        if len(dt)==0:continue
        #Print actual graph
        redo=True
        while(redo):
            fig, ax = plt.subplots()
            fig.set_size_inches(8,8)
            ax.set_xlabel('Real proportions',fontsize=16)
            ax.set_ylabel(y_lab,fontsize=16)
            pop=0
            
            #for e in ['General','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age']:

            redo = False
            for e in ['General','Sex','Sex-Age', 'Sex-Race']:
                dat = dt.drop(['q1','q2','raceeth'],axis=1).groupby('site').median()
                pop = dat['Population'].median()
                if (dat['W.T'] > axis_lim[1]).sum() > 1:
                    axis_lim[1] = max(dat['W.T'])*1.05
                    redo = True
                    plt.close()
                    break
                if (dat[e] > axis_lim[1]).sum() > 1:
                    axis_lim[1] = max(dat[e])*1.05
                    redo = True
                    plt.close()
                    break
                z = np.polyfit(dat['W.T'], dat[e], 1)
                p = np.poly1d(z)
                #icc_u = calculate_icc(dat)[0][0]
                plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['q2']==s)&(icc['q1']=='All')&(icc['raceeth']=='All'),e].values[0],3)))
                for i, txt in enumerate(dat.index):
                    ax.annotate(txt, (dat['W.T'][i], dat[e][i]))
                #ax.annotate(dat.index,(dat['Truth'],dat['Proportion']))
                plt.plot(axis_lim, p(axis_lim), linestyle=(0,(5,5)))
        
        plt.plot(np.linspace(axis_lim[0],axis_lim[1],34), np.linspace(axis_lim[0],axis_lim[1],34), color = 'gray',linestyle='solid')
        ax.legend(loc="upper left",fontsize=14)
        ax.set_xlim(axis_lim)
        ax.set_ylim(axis_lim)
        if s!='All': s=int(float(s))
        ax.set_title('Predicted proportions of LGB individuals \n by real proportions \nSex = '+sex_dic[s]+'   Age = All   Race = All  # = '+str(int(pop)), fontsize=20)
        
        fig.savefig(path+ r'Det-Sex='+str(s)+'.png')
        plt.close()
        axis_lim=axis_limit.copy()
        
def age_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['q2','raceeth','q1'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Age','Sex-Race', 'Race-Age', 'q2','q1','raceeth']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['q1']):
        #if s!='All': s=int(float(s))
        dt = dl[(dl['q1']==s) & (dl['W.T']>0)&(dl['q2']=='All')&(dl['raceeth']=='All')]
        if len(dt)==0:continue
        #Print actual graph
        redo=True
        while(redo):
            fig, ax = plt.subplots()
            fig.set_size_inches(8,8)
            ax.set_xlabel('Real proportions',fontsize=16)
            ax.set_ylabel(y_lab,fontsize=16)
            pop=0
            
            #for e in ['General','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age']:

            redo = False
            for e in ['General','Age','Sex-Age', 'Race-Age']:
                dat = dt.drop(['q1','q2','raceeth'],axis=1).groupby('site').median()
                pop = dat['Population'].median()
                if (dat['W.T'] > axis_lim[1]).sum() > 1:
                    axis_lim[1] = max(dat['W.T'])*1.05
                    redo = True
                    plt.close()
                    break
                if (dat[e] > axis_lim[1]).sum() > 1:
                    axis_lim[1] = max(dat[e])*1.05
                    redo = True
                    plt.close()
                    break
                z = np.polyfit(dat['W.T'], dat[e], 1)
                p = np.poly1d(z)
                #icc_u = calculate_icc(dat)[0][0]
                plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['q1']==s)&(icc['q2']=='All')&(icc['raceeth']=='All'),e].values[0],3)))
                for i, txt in enumerate(dat.index):
                    ax.annotate(txt, (dat['W.T'][i], dat[e][i]))
                #ax.annotate(dat.index,(dat['Truth'],dat['Proportion']))
                plt.plot(axis_lim, p(axis_lim), linestyle=(0,(5,5)))
        
        plt.plot(np.linspace(axis_lim[0],axis_lim[1],34), np.linspace(axis_lim[0],axis_lim[1],34), color = 'gray',linestyle='solid')
        ax.legend(loc="upper left",fontsize=14)
        ax.set_xlim(axis_lim)
        ax.set_ylim(axis_lim)
        if s!='All': s=int(float(s))
        ax.set_title('Predicted proportions of LGB individuals \n by real proportions \nSex = All   Age = '+age_dic[s]+'   Race = All  # = '+str(int(pop)), fontsize=20)
        
        fig.savefig(path+ r'Det-Age='+str(s)+'.png')
        plt.close()
        axis_lim=axis_limit.copy()
                
def race_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['q2','raceeth','q1'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Race','Sex-Race', 'Race-Age', 'q2','q1','raceeth']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['raceeth']):
        #if s!='All': s=int(float(s))
        dt = dl[(dl['raceeth']==s) & (dl['W.T']>0)&(dl['q2']=='All')&(dl['q1']=='All')]
        if len(dt)==0:continue
        #Print actual graph
        redo=True
        while(redo):
            fig, ax = plt.subplots()
            fig.set_size_inches(8,8)
            ax.set_xlabel('Real proportions',fontsize=16)
            ax.set_ylabel(y_lab,fontsize=16)
            pop=0
            
            #for e in ['General','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age']:

            redo = False
            for e in ['General','Race','Sex-Race', 'Race-Age']:
                dat = dt.drop(['q1','q2','raceeth'],axis=1).groupby('site').median()
                pop = dat['Population'].median()
                if (dat['W.T'] > axis_lim[1]).sum() > 1:
                    axis_lim[1] = max(dat['W.T'])*1.05
                    redo = True
                    plt.close()
                    break
                if (dat[e] > axis_lim[1]).sum() > 1:
                    axis_lim[1] = max(dat[e])*1.05
                    redo = True
                    plt.close()
                    break
                z = np.polyfit(dat['W.T'], dat[e], 1)
                p = np.poly1d(z)
                #icc_u = calculate_icc(dat)[0][0]
                plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['raceeth']==s)&(icc['q2']=='All')&(icc['q1']=='All'),e].values[0],3)))
                for i, txt in enumerate(dat.index):
                    ax.annotate(txt, (dat['W.T'][i], dat[e][i]))
                #ax.annotate(dat.index,(dat['Truth'],dat['Proportion']))
                plt.plot(axis_lim, p(axis_lim), linestyle=(0,(5,5)))
        
        plt.plot(np.linspace(axis_lim[0],axis_lim[1],34), np.linspace(axis_lim[0],axis_lim[1],34), color = 'gray',linestyle='solid')
        ax.legend(loc="upper left",fontsize=14)
        ax.set_xlim(axis_lim)
        ax.set_ylim(axis_lim)
        if s!='All': s=int(float(s))
        ax.set_title('Predicted proportions of LGB individuals \n by real proportions \nSex = All   Age = All   Race = '+race_dic[s]+'  # = '+str(int(pop)), fontsize=20)
        
        fig.savefig(path+ r'Det-Race='+str(s)+'.png')
        plt.close()
        axis_lim=axis_limit.copy()        
        
#all_icc_figures(st_total,icc,['q2','raceeth','q1'])
#sex_icc_figures(st_total,icc,['q2','raceeth','q1'])
#age_icc_figures(st_total,icc,['q2','raceeth','q1'])
#race_icc_figures(st_total,icc,['q2','raceeth','q1'])

rake(st_total, ['General','Sex'])

#r'''
r'''
###FIGURE
def seg_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['SexID','RaceID','AgeID'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\PreviousWork\Figures/', y_lab:str = 'Estimated proportions'):
    dl=dl[dl['Year']==2].dropna()
    icc = icc[icc['Year']==2]
    icc.fillna('All',inplace=True)
    dl['Truth'] = pd.to_numeric(dl['Truth'])
    axis_lim=axis_limit.copy()
    for c in ['Residual','ResSex','ResRace','ResAge','ResSexRace','ResSexAge','ResRaceAge']:
        dl.loc[:,c] = pd.to_numeric(dl[c])
        dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c[:-2]]!='All',c[:-2]] = pd.to_numeric(icc.loc[icc[c[:-2]]!='All',c[:-2]])

    k=0
    while k < len(pd.unique(dl['SexID'])):
        if k==0:
            plt.close()
            fig, ax = plt.subplots()
            fig.set_size_inches(8,8)
            ax.set_xlabel('Real proportions',fontsize=16)
            ax.set_ylabel(y_lab,fontsize=16)
        s=pd.unique(dl['SexID'])[k]
        if len(icc.loc[(icc['q2']==s)&(icc['Race']=='All') & (icc['Age']=='All'),'ICC_ResSex'])==0:continue
        dt = dl[dl['SexID']==s]
        dat = dt.drop(cols+['Dataset'],axis=1).groupby('State').median()
        if (dat['Truth'] > axis_lim[1]).sum() > 1:
            axis_lim[1] = max(dat['Truth'])*1.05
            k=-1
        if (dat['q2'] > axis_lim[1]).sum() > 1:
            axis_lim[1] = max(dat['q2'])*1.05
            k=-1
        z = np.polyfit(dat['Truth'], dat['q2'], 1)
        p = np.poly1d(z)
        plt.scatter(x = dat['Truth'], y = dat['q2'], label = sex_dic[s] +', ICC: '+str(round(icc.loc[(icc['q2']==s)&(icc['Race']=='All') & (icc['Age']=='All'),'ICC_ResSex'].sum(),3)))
        for i, txt in enumerate(dat.index):
            ax.annotate(txt, (dat['Truth'][i], dat['q2'][i]))
        plt.plot(axis_lim, p(axis_lim), linestyle=(0,(5,5)))
        k = k+1
    plt.plot(np.linspace(axis_lim[0],axis_lim[1],34), np.linspace(axis_lim[0],axis_lim[1],34), color = 'gray',linestyle='solid')
    ax.legend(loc="upper left",fontsize=14)
    ax.set_xlim(axis_lim)
    ax.set_ylim(axis_lim)
    if s!='All': s=int(float(s))
    ax.set_title('Predicted proportions of LGB individuals \n by real proportions \nAge = All   Race = All', fontsize=20)
    
    fig.savefig(path+ r'Det-Sex='+str(s)+'-Age=All-Race=All.png')
    plt.close()
        
    for r in pd.unique(dl.loc[dl['SexID']==s,'RaceID']):
        #if r!='All': r=int(float(r))
        for a in pd.unique(dl.loc[(dl['SexID']==s) & (dl['RaceID']==r),'AgeID']):
            #if a!='All': a=int(float(a))
            dt = dl[(dl['SexID']==s) & (dl['AgeID']==a) & (dl['RaceID']==r) & (dl['Truth']>0)]
            if len(dt)==0:continue
            #dt = dt[dt['Proportion']<.35]
            colors = {'2017, No Q65':'Red', 'Naive':'Green', '2017, Use Q65':'Blue', 'NN':'Blue','Spec-RF':'Pink', 'Spec-Naive':'Gray', 'Spec-NN':'Black'}
            #Print actual graph
            fig, ax = plt.subplots()
            fig.set_size_inches(8,8)
            ax.set_xlabel('Real proportions',fontsize=16)
            ax.set_ylabel(y_lab,fontsize=16)
            
            for c in id_dict[0]:
                for e in pd.unique(dt[c]):
                    if len(id_dict[col]) > 1:
                        for f in pd.unique(dt[c]):
                            'a'
                    if len(icc.loc[(icc['Dataset']==c) & (icc['Age']==a)&(icc['Race']==r) & (icc['q2']==s),'ICC_'+seg_dict[col]])==0: continue
                    dat = dt[(dt['Dataset']==c)&(dt[c]==e)]
                    dat = dat.drop(['AgeID','Dataset','SexID','RaceID'],axis=1).groupby('State').median()
                    if (dat['Truth'] > axis_lim[1]).sum() > 1: axis_lim[1] = max(dat['Truth'])*1.05
                    if (dat[que_dict[col]] > axis_lim[1]).sum() > 1: axis_lim[1] = max(dat[que_dict[col]])*1.05
                    z = np.polyfit(dat['Truth'], dat['Proportion'], 1)
                    p = np.poly1d(z)
                    #icc_u = calculate_icc(dat)[0][0]
                    plt.scatter(x = dat['Truth'], y = dat[que_dict[col]], label = seg_dict[col] +', ICC: '+str(round(icc.loc[(icc['Dataset']==c) & (icc['Age']==a)&(icc['Race']==r) & (icc['q2']==s),'ICC_'+seg_dict[col]].values[0],3)), color = colors[c])
                    for i, txt in enumerate(dat.index):
                        ax.annotate(txt, (dat['Truth'][i], dat['Proportion'][i]))
                    #ax.annotate(dat.index,(dat['Truth'],dat['Proportion']))
                    plt.plot(axis_lim, p(axis_lim), color = colors[c],linestyle=(0,(5,5)))
                
            plt.plot(np.linspace(axis_lim[0],axis_lim[1],34), np.linspace(axis_lim[0],axis_lim[1],34), color = 'gray',linestyle='solid')
            ax.legend(loc="upper left",fontsize=14)
            ax.set_xlim(axis_lim)
            ax.set_ylim(axis_lim)
            if s!='All': s=int(float(s))
            if r!='All': r=int(float(r))
            if a!='All': a=int(float(a))
            ax.set_title('Predicted proportions of LGB individuals \n by real proportions \nSex = '+sex_dic[s]+'   Age = '+age_dic[a]+'   Race = '+race_dic[r], fontsize=20)
            
            fig.savefig(path+ r'Det-Sex='+str(s)+'-Age='+str(a)+'-Race='+str(r)+'.png')
            plt.close()
            axis_lim=axis_limit.copy()

seg_icc_figures(st[st['Year']==2],all_icc[all_icc['Year']==2])

def reza_figures(dl:pd.DataFrame(),col:str):
    dl = dl[(dl['Dataset']=='2017, Use Q65')&(dl['Year']==2)]
    alls = [c for c in ['q2','Age','Race'] if c!=col]
    dl = dl[(dl[alls]=='All').sum(axis=1)==len(alls)]
    dl = dl[dl[col]!='All']
    fig, ax = plt.subplots(nrows=1,ncols=len(pd.unique(dl[col])))
    fig.set_size_inches(8,8)
    i = 0
    for x in pd.unique(dl[col]):
        dt = dl[(dl[col]==x) & (dl['Truth']>0)]
        ax[i].scatter(x=dt['Age'], y= dt['Proportion'])
        ax[i].set_ylim([0,1])
        i = i+1
'''
    
#reza_figures(st,'q2')