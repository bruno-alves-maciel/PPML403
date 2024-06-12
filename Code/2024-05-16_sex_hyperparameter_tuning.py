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
import zipfile
from random import choice
from scipy.stats import sem

ROOT_DIR = os.getcwd() + r'/../'
sex_dic = {1:'Female', 2:'Male','All':'All sexes'}
age_dic = {1:'12y', 2:'13y',3:'14y',4:'15y',5:'16y',6:'17y',7:'18y','All':'All ages'}
race_dic = {1:r'White',2:r'Black',3:r'Latino',4:r'Other','All':'All races'}    


def confidence_interval(data):
    mean = data.mean()
    std = data.std()
    n = len(data)
    dof = n - 1
    t_value = t.ppf(0.95, dof)  # 95% confidence interval
    margin_error = t_value * (std / np.sqrt(n))
    return (mean - margin_error, mean + margin_error)


def ICC(dll:pd.DataFrame()):
    dt=dll.copy()
    dll['Type'] = 'Estimates'
    dt.loc[:,'Estimate'] = dt['Truth'].values
    dt.loc[:,'Type'] = 'Truth'
    dt = pd.concat([dt,dll],axis=0).reset_index(drop=True)
    dt.reset_index(drop=True,inplace=True)
    return intraclass_corr(dt, targets='State',raters='Type',ratings='Estimate').iloc[5,2]

#Calculates Mean Absolute Percentage Error weighted by the total weights of each state, rather than keeping each state with the 
#  same weight relative to the other (which would be useful to ignore differences in sample size per state).
def MAPE(dt:pd.DataFrame()):
#    dt['Residual'] = (dt['Truth']-dt['Estimate'])/dt['Truth']
    dt['Residual'] = (dt['Truth']-dt['Estimate'])
    dt.loc[dt['Residual']<0,'Residual'] = -dt.loc[dt['Residual']<0,'Residual']
    dt['W.Res'] = dt['Residual']*dt['weight']
    return dt['W.Res'].sum()/dt['weight'].sum()

#Normality assumption
#   General: Shapiro-p=.205
#   1st-Level: 
def CI(dt:pd.DataFrame()):
    dt['CI'] = [[dt.loc[i,'CI'][0]/dt.loc[i,'WW'],dt.loc[i,'CI'][1]/dt.loc[i,'WW']] for i in dt.index]
    dt['Within'] = [0 if (dt.loc[i,'Estimate'] < dt.loc[i,'CI'][0]) | (dt.loc[i,'Estimate'] > dt.loc[i,'CI'][1]) else 1 for i in dt.index]
    return dt['Within'].mean()

def Loss(dl:pd.DataFrame(),weights, dt_s, group = ['State']):
    dl.loc[:,'Truth']=dl.loc[:,'Truth']*weights.values
    dl.loc[:,'Estimate']=dl.loc[:,'Estimate']*weights.values
    dl['weight']=weights.values
    dl['State'] = dt_s.values
    
    dll = dl.groupby(group,as_index=False)[['weight','Truth','Estimate']].sum()
    dll['W.Estimate'] = dll['Estimate'].values
    dll['Truth'] = dll['Truth']/dll['weight'].values
    dll['Estimate'] = dll['Estimate']/dll['weight'].values
    
    icc = ICC(dll.copy())
    #mape =  MAPE(dll.copy())
    
    #dll['CI'] = dl.groupby(group)['Estimate'].agg(confidence_interval).values
    #dll['WW'] = dl.groupby(group)['weight'].mean().values
    
    #ci = CI(dll.copy())
    
    #we = dll['weight'].median()
    #pop = dl.groupby(group)['weight'].count().median()
    
    return icc

def test_hype(X: pd.DataFrame, y: pd.Series(), dt: pd.Series(), w:pd.Series()=None):
    
    # Define the parameter grid
    param_dist = {
        'n_estimators': [50, 100, 150, 200],
        'max_depth': [10, 12, 14, 16],
        'min_samples_split': [2, 5, 10, 15],
        'max_features': [round(len(X.columns)/4), round(len(X.columns)/3), round(len(X.columns)/2)],
        'bootstrap': [True, False]
    }
    
    error = -10e10
    icc = -1000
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
        cur_icc=-1
        est=pd.DataFrame(columns=['Estimate'])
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
            est = pd.concat([est,pd.DataFrame(y_p,columns=['Estimate'])],axis=0).reset_index(drop=True)
        results = pd.DataFrame(y.values,columns = ['Truth'])
        results['Estimate'] = est.values
        metrics = Loss(results,w,dt)
        try:
            if metrics > error:
                error = metrics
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

#{'n_estimators': 200, 'max_depth': 12, 'min_samples_split': 10, 'max_features': 169, 'bootstrap': False}
#ICC = .79333
#{'n_estimators': 100, 'max_depth': 16, 'min_samples_split': 2, 'max_features': 225, 'bootstrap': False}
#F:{'n_estimators': 150, 'max_depth': 16, 'min_samples_split': 15, 'max_features': 168, 'bootstrap': False}


ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']
#['AK','CA','WY'] do not have 2021 data available, but do have older YRBS
#AL, GA was not found; SC asks 64, but not significative; ID, LA, MT, SD, TN did not have the question.
#CO has an YRBS equivalent with Q64 (https://bouldercounty.gov/families/youth/results/)
#quest={'q64_4.0':'sex with m and f', 'q25_1.0':'feeling hopeless','q25_2.0':'not feeling hopeless','q2_1.0':'female','q26_2.0':'not considering suicide','q26_1.0':'considering suicide','q_64_3.0':'sex with m only','q2_2.0':'male', 'q64_2.0':'sex with f only', 'q64_1.0':'no sex ever'}

#r'''
#only 19 questions remain if remove the ones with states missing: 14, 24, 28, 47, 65, 77, 78
'''     ['sitecode', 'age_is_missing', 'sex_is_missing', 'grade_is_missing',
           'race4_is_missing', 'race7_is_missing', 'stheight_is_missing',
           'stweight_is_missing', 'bmi_is_missing', 'bmipct_is_missing',
           'qnobese_is_missing', 'qnowt_is_missing', 'q14_is_missing',
           'q24_is_missing', 'q28_is_missing', 'q47_is_missing', 'q65_is_missing',
           'q77_is_missing', 'q78_is_missing']'''

#r'''
def read_csv(path:str = ROOT_DIR+r'Output/', filename:str = r'complete-dl'):
    with zipfile.ZipFile(path+filename+'.zip', 'r') as zip_ref:
        zip_ref.extractall(path)
    dl = pd.read_csv(path+filename+'.csv', index_col=0)
    os.remove(path+filename+'.csv')
    return dl
    
dl = read_csv(path = ROOT_DIR+r'Input/', filename = 'temp21')

dl.loc[dl['age']<3, 'age'] = 3

#dl=q66_dt.copy()
col = dl.columns[~dl.applymap(type).eq(str).any()]

col = [c for c in col if (dl[c]%1).sum()!=0]

for c in col:
    dl[c] = pd.to_numeric(dl[c])

'''
def calc_frequencies(dl:pd.DataFrame, x = None, r = None, a = None):
    if x == None:
        if r == None:
            return dl.loc[dl['age']==a,'weight'].sum()/dl['weight'].sum(),(dl[dl['age']==a].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()
        if a == None:
            return dl.loc[dl['race4']==r,'weight'].sum()/dl['weight'].sum(),(dl[dl['race4']==r].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()
        return dl.loc[(dl['age']==a)&(dl['race4']==r),'weight'].sum()/dl['weight'].sum(),(dl[(dl['age']==a)&(dl['race4']==r)].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()
    if r == None:
        if a == None:
            return dl.loc[dl['sex']==x,'weight'].sum()/dl['weight'].sum(),(dl[dl['sex']==x].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()
        return dl.loc[(dl['age']==a)&(dl['sex']==x),'weight'].sum()/dl['weight'].sum(),(dl[(dl['age']==a)&(dl['sex']==x)].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()
    if a == None:
        return dl.loc[(dl['sex']==x)&(dl['race4']==r),'weight'].sum()/dl['weight'].sum(),(dl[(dl['sex']==x)&(dl['race4']==r)].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()
    return dl.loc[(dl['sex']==x)&(dl['age']==a)&(dl['race4']==r),'weight'].sum()/dl['weight'].sum(),(dl[(dl['sex']==x)&(dl['age']==a)&(dl['race4']==r)].groupby(['sitecode'],as_index=False)['weight'].sum()['weight']/dl.groupby(['sitecode'])['weight'].sum().reset_index(drop=True)).median()

frequency_table = pd.DataFrame(columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])

for x in [1,2]:
    for r in [1,2,3,4]:
        for a in [3,4,5,6,7]:
            freq = calc_frequencies(dl,x,r,a)
            row = pd.DataFrame([[sex_dic[x],race_dic[r],age_dic[a],freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
            frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
        freq = calc_frequencies(dl,x,r)
        row = pd.DataFrame([[sex_dic[x],race_dic[r],'All ages',freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
        frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
    for a in [3,4,5,6,7]:
        freq = calc_frequencies(dl,x,a=a)
        row = pd.DataFrame([[sex_dic[x],'All races',age_dic[a],freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
        frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
    freq = calc_frequencies(dl,x)
    row = pd.DataFrame([[sex_dic[x],'All races','All ages',freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
    frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
for r in [1,2,3,4]:
    for a in [3,4,5,6,7]:
        freq = calc_frequencies(dl,r=r,a=a)
        row = pd.DataFrame([['All sexes',race_dic[r],age_dic[a],freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
        frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
    freq = calc_frequencies(dl,r=r)
    row = pd.DataFrame([[sex_dic['All'],race_dic[r],'All ages',freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
    frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
for a in [3,4,5,6,7]:
    freq = calc_frequencies(dl,a=a)
    row = pd.DataFrame([[sex_dic['All'],'All races',age_dic[a],freq[0]*100,freq[1]*100]],columns = ['Sex','Race','Age',r'National weighted frequency (%)', r'Median state frequency (weighted %)'])
    frequency_table = pd.concat([frequency_table,row],axis=0).reset_index(drop=True)
frequency_table.to_csv(ROOT_DIR+r'Output/frequency_table.csv')
'''
#Sex == 1: {'n_estimators': 150, 'max_depth': 16, 'min_samples_split': 15, 'max_features': 168, 'bootstrap': False}
#Sex == 2: {'n_estimators': 100, 'max_depth': 16, 'min_samples_split': 2, 'max_features': 225, 'bootstrap': False}

for x in pd.unique(dl['sex']):       #Sex
    dl_x = dl[dl['sex']==x]
    #X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2','General','Sex', 'Age', 'Race','Sex-Race','Sex-Age','Race-Age'],axis=1)
    X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2','sexpart_is_missing','sexpart2_is_missing'],axis=1)
    y = dl_x['LGB_id']
    w = dl_x['weight']

    cont_X = dl_x[col[1:]]
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
    test_hype(X, y, dl_x['sitecode'],dl_x['weight'])
    for state in pd.unique(dl_x['sitecode']):
        if len(dl[(dl['sex']==x)&(dl['sitecode']==state)]) > 0: dl.loc[(dl['sex']==x)&(dl['sitecode']==state),'Sex'] = test_hyper(state, X, y, dl_x['sitecode'],w)
        for r in pd.unique(dl['race4']):
            c = [col for col in X.columns if 'race4' in col]
            if len(dl[(dl['sex']==x)&(dl['sitecode']==state) &(dl['race4']==r)])>0: dl.loc[(dl['sex']==x)&(dl['sitecode']==state) &(dl['race4']==r),'Sex-Race'] = gen_loo_preds_for_state(state, X[(dl_x['race4']==r).values].drop(c,axis=1), y[dl_x['race4']==r], dl_x.loc[dl_x['race4']==r,'sitecode'],dl_x.loc[dl_x['race4']==r,'weight'])
        for a in pd.unique(dl['age']):
            c = [col for col in X.columns if col[:3]=='age']
            if len(dl[(dl['sex']==x)&(dl['sitecode']==state) &(dl['age']==a)])>0: dl.loc[(dl['sex']==x)&(dl['sitecode']==state) &(dl['age']==a),'Sex-Age'] = gen_loo_preds_for_state(state, X[(dl_x['age']==a).values].drop(c,axis=1), y[dl_x['age']==a], dl_x.loc[dl_x['age']==a,'sitecode'],dl_x.loc[dl_x['age']==a,'weight'])
dl.to_csv(ROOT_DIR+r'Output/sex_predictions_noq64.csv')
'''
r'''
dl=pd.read_csv(ROOT_DIR+r'Output/sex_predictions_noq64.csv',index_col=0)

col = dl.columns[~dl.applymap(type).eq(str).any()]
col = [c for c in col if (dl[c]%1).sum()!=0][:-4]

for r in pd.unique(dl['race4']):
    dl_x = dl[dl['race4']==r]
    X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2','General','Sex', 'Age', 'Race','Sex-Race','Sex-Age','Race-Age'],axis=1)
    y = dl_x['LGB_id']
    w = dl_x['weight']

    cont_X = dl_x[col[1:]]
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
    for state in pd.unique(dl_x['sitecode']):
        if len(dl[(dl['race4']==r)&(dl['sitecode']==state)]) > 0: dl.loc[(dl['race4']==r)&(dl['sitecode']==state),'Race'] = gen_loo_preds_for_state(state, X, y, dl_x['sitecode'])
        for a in pd.unique(dl['age']):
            c = [col for col in X.columns if col[:3]=='age']
            if len(dl[(dl['race4']==r)&(dl['sitecode']==state) &(dl['age']==a)])>0:
                try: dl.loc[(dl['race4']==r)&(dl['sitecode']==state) &(dl['age']==a),'Race-Age'] = gen_loo_preds_for_state(state, X[(dl_x['age']==a).values].drop(c,axis=1), y[dl_x['age']==a], dl_x.loc[dl_x['age']==a,'sitecode'])
                except:
                    print('A')
dl.to_csv(ROOT_DIR+r'Output/race_predictions.csv')

for a in pd.unique(dl['age']):
    dl_x = dl[dl['age']==a]
    X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','sexpart','sexpart2','General','Sex', 'Age', 'Race','Sex-Race','Sex-Age','Race-Age'],axis=1)
    y = dl_x['LGB_id']
    w = dl_x['weight']

    cont_X = dl_x[col[1:]]
    ohe = OneHotEncoder(dtype=bool,sparse_output=False)
    s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
    X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
    X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
    for state in pd.unique(dl_x['sitecode']):
        if len(dl[(dl['age']==a)&(dl['sitecode']==state)]) > 0: dl.loc[(dl['age']==a)&(dl['sitecode']==state),'Age'] = gen_loo_preds_for_state(state, X, y, dl_x['sitecode'])

dl.to_csv(ROOT_DIR+r'output/age_predictions.csv')

    

'''
#'''
#dl = pd.read_csv(ROOT_DIR+r'output/partial.csv',index_col=0)
dl = pd.read_csv(ROOT_DIR+r'Output/age_predictions.csv',index_col=0)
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
st_total.to_csv(ROOT_DIR+r'output/state_aggregated_rf_predictions.csv')
r'''

#Sex
st = dl.groupby(['sitecode','sex'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['sitecode','sex'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['sitecode','sex'],as_index=False)['weight'].count()['weight']
st_sex = st.copy()

#Race
st = dl.groupby(['sitecode','race4'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['sitecode','race4'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['sitecode','race4'],as_index=False)['weight'].count()['weight']
st_race = st.copy()

#Age
st = dl.groupby(['sitecode','age'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['sitecode','age'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['sitecode','age'],as_index=False)['weight'].count()['weight']
st_age = st.copy()

#Sex-Race
st = dl.groupby(['sitecode','sex','race4'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['sitecode','sex','race4'],as_index=False)['weight'].sum()
st['Population'] = dl.groupby(['sitecode','sex','race4'],as_index=False)['weight'].count()['weight']
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']

st_sex_race = st.copy()

#Sex-Age
st = dl.groupby(['sitecode','sex','age'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['sitecode','sex','age'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['sitecode','sex','age'],as_index=False)['weight'].count()['weight']
st_sex_age = st.copy()

#Race-Age
st = dl.groupby(['sitecode','race4','age'],as_index=False)[dl.columns[-8:]].sum()
aux = dl.groupby(['sitecode','race4','age'],as_index=False)['weight'].sum()
for c in st.columns[-8:]: st.loc[:,c] = st[c]/aux['weight']
st['Population'] = dl.groupby(['sitecode','race4','age'],as_index=False)['weight'].count()['weight']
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
    
    #m = rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']=='All'),['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].sum()
    
    #Sex
    st = dl.groupby(['sex'],as_index=False)[dl.columns[-7:]].sum()
    aux = dl.groupby(['sex'],as_index=False)['weight'].sum()
    for c in st.columns[-7:]: st.loc[:,c] = st[c]/aux['weight']
    st['Population'] = dl.groupby(['sex'],as_index=False)['sitecode'].count()['sitecode']
    st = st['W.Sex']*st['Population']
    ##Female = 83909
    den = st[0]
    num = rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']==1)&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()['W.Sex'].sum()
    m=num/den
    aux = rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']==1)&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    aux.loc[:,'W.T':] = aux.loc[:,'W.T':]*m
    
    den = rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']!='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    num = rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']]
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['sitecode']
    
    aux = rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),cols]
    aux['sitecode']=rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),'sitecode']
    aux.reset_index(drop=True,inplace=True)
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Sex'].values
    
    #Race
    num = aux.copy()
    den = rk.loc[(rk['age']=='All')&(rk['race4']!='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['sitecode']
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Race'].values
    
    #Age
    num = aux.copy()
    den = rk.loc[(rk['age']!='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['sitecode']
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Age'].values
    
    #Sex-Race
    num = aux.copy()
    den = rk.loc[(rk['age']=='All')&(rk['race4']!='All')&(rk['sex']!='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['sitecode']
    for c in cols: aux.loc[:,c] = aux[c].values/m['W.Sex-Race'].values
    
    #Sex-Age
    num = aux
    den = rk.loc[(rk['age']!='All')&(rk['race4']=='All')&(rk['sex']!='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['sitecode']
    for c in cols: aux.loc[:,c] = aux[c].values*m['W.Sex-Age'].values
    
    #Race-Age
    num = aux
    den = rk.loc[(rk['age']!='All')&(rk['race4']!='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),['sitecode','W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].groupby(['sitecode'],as_index=False).sum()
    m=pd.DataFrame(num[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values/den[['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].values, columns = cols)
    m['State'] = num['sitecode']
    for c in cols: aux.loc[:,c] = aux[c].values*m['W.Race-Age'].values
    
    
    rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),'W.Sex'].sum()
    rk.loc[(rk['age']=='All')&(rk['race4']=='All')&(rk['sex']=='All')&(rk['sitecode']!='All'),['W.T','W.Sex','W.Race','W.Age','W.Sex-Race','W.Sex-Age','W.Race-Age']].sum()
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
icc = st_total.drop(['sitecode'],axis=1).groupby(['sex','race4','age'],as_index=False).mean()
icc.loc[:,cols] = 0
aux=st_total.copy()
aux['Type']='Estimate'
aux2 = aux.copy()
aux2['Type'] = 'Truth'
for c in cols: aux2.loc[:,c] = aux2['W.T']
aux = pd.concat([aux,aux2],axis=0)
    
for x in pd.unique(icc['sex']):
    for r in pd.unique(icc['race4']):
        for a in pd.unique(icc['age']):
            mask = (res['sex']==x) & (res['race4']==r) & (res['age']==a)
            r'''
r'''
            for s in pd.unique(res.loc[mask,'sitecode']):
                for c in cols: mu.loc[mask & (res['sitecode']==s),c] = res.loc[mask & (res['sitecode']!=s),c].mean()
                for c in cols: std.loc[mask & (res['sitecode']==s),c] = res.loc[mask & (res['sitecode']!=s),c].std()
                
                for c in cols:
                    ci = t.interval(.95, scale=std.loc[mask & (std['sitecode']==s),c],loc=mu.loc[mask & (mu['sitecode']==s),c], df = len(pd.unique(res.loc[mask & (res['sitecode']!=s),'sitecode']))-1)
                    lb.loc[mask & (lb['sitecode']==s),c] = st_total.loc[mask & (st_total['sitecode']==s),c]+ci[0]
                    ub.loc[mask & (ub['sitecode']==s),c] = st_total.loc[mask & (st_total['sitecode']==s),c]+ci[1]
            '''
'''
            mask = (icc['sex']==x) & (icc['race4']==r) & (icc['age']==a)
            for c in cols:
                if len(aux.loc[(aux['sex']==x) & (aux['race4']==r) & (aux['age']==a),:]) > 5:
                       icc.loc[mask,c] = intraclass_corr(aux.loc[(aux['sex']==x) & (aux['race4']==r) & (aux['age']==a),:], targets='sitecode',raters='Type',ratings=c).iloc[5,2]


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

#icc.rename({'sex':'Sex','age':'Age','race4':'Race'},axis=1,inplace=True)
st_total.fillna('All',inplace=True)

sex_dic = {1:'Female', 2:'Male','All':'All'}
age_dic = {1:'12y', 2:'13y',3:'14y',4:'15y',5:'16y',6:'17y',7:'18y','All':'All'}
race_dic = {1:r'Indian/Alaska',2:r'Asian',3:r'Black',4:r'Hawaiian/PI',5:r'White',6:r'Latino',7:r'Multiple-Hispanic',8:'Multiple-Not Hispanic',9:'Missing',11:'Other','All':'All'}    

def all_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['sex','race4','age'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age', 'sex','age','race4']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['sex']):
        #if s!='All': s=int(float(s))
        for r in pd.unique(dl.loc[dl['sex']==s,'race4']):
            #if r!='All': r=int(float(r))
            for a in pd.unique(dl.loc[(dl['sex']==s) & (dl['race4']==r),'age']):
                #if a!='All': a=int(float(a))
                dt = dl[(dl['sex']==s) & (dl['age']==a) & (dl['race4']==r) & (dl['W.T']>0)]
                if len(dt)==0:continue
                #dt = dt[dt['Proportion']<.35]
                #colors = {'2017, No Q65':'Red', 'Naive':'Green', '2017, Use Q65':'Blue', 'NN':'Blue','Spec-RF':'Pink', 'Spec-Naive':'Gray', 'Spec-NN':'Black'}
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
                        if len(icc.loc[(icc['age']==a)&(icc['race4']==r) & (icc['sex']==s),e])==0: continue
                        dat = dt.drop(['age','sex','race4'],axis=1).groupby('sitecode').median()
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
                        plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['age']==a)&(icc['race4']==r) & (icc['sex']==s),e].values[0],3)))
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
                
def sex_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['sex','race4','age'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Sex','Sex-Race', 'Sex-Age', 'sex','age','race4']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['sex']):
        #if s!='All': s=int(float(s))
        dt = dl[(dl['sex']==s) & (dl['W.T']>0)&(dl['age']=='All')&(dl['race4']=='All')]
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
                dat = dt.drop(['age','sex','race4'],axis=1).groupby('sitecode').median()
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
                plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['sex']==s)&(icc['age']=='All')&(icc['race4']=='All'),e].values[0],3)))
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
        
def age_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['sex','race4','age'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Age','Sex-Race', 'Race-Age', 'sex','age','race4']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['age']):
        #if s!='All': s=int(float(s))
        dt = dl[(dl['age']==s) & (dl['W.T']>0)&(dl['sex']=='All')&(dl['race4']=='All')]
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
                dat = dt.drop(['age','sex','race4'],axis=1).groupby('sitecode').median()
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
                plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['age']==s)&(icc['sex']=='All')&(icc['race4']=='All'),e].values[0],3)))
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
                
def race_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['sex','race4','age'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\YRBS\figure/2021_ICC_simple/', y_lab:str = 'Estimated proportions'):
    dl=dl.dropna()
    dl['W.T'] = pd.to_numeric(dl['W.T'])
    axis_lim=axis_limit.copy()
    for c in ['W.T','Race','Sex-Race', 'Race-Age', 'sex','age','race4']:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        #dl.loc[:,que_dict[c]] = pd.to_numeric(dl[que_dict[c]])
    for c in cols:
        dl.loc[dl[c]!='All',c] = pd.to_numeric(dl.loc[dl[c]!='All',c])
        icc.loc[icc[c]!='All',c] = pd.to_numeric(icc.loc[icc[c]!='All',c])
    for s in pd.unique(dl['race4']):
        #if s!='All': s=int(float(s))
        dt = dl[(dl['race4']==s) & (dl['W.T']>0)&(dl['sex']=='All')&(dl['age']=='All')]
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
                dat = dt.drop(['age','sex','race4'],axis=1).groupby('sitecode').median()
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
                plt.scatter(x = dat['W.T'], y = dat[e], label = e +', ICC: '+str(round(icc.loc[(icc['race4']==s)&(icc['sex']=='All')&(icc['age']=='All'),e].values[0],3)))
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
        
#all_icc_figures(st_total,icc,['sex','race4','age'])
#sex_icc_figures(st_total,icc,['sex','race4','age'])
#age_icc_figures(st_total,icc,['sex','race4','age'])
#race_icc_figures(st_total,icc,['sex','race4','age'])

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
        if len(icc.loc[(icc['sex']==s)&(icc['Race']=='All') & (icc['Age']=='All'),'ICC_ResSex'])==0:continue
        dt = dl[dl['SexID']==s]
        dat = dt.drop(cols+['Dataset'],axis=1).groupby('State').median()
        if (dat['Truth'] > axis_lim[1]).sum() > 1:
            axis_lim[1] = max(dat['Truth'])*1.05
            k=-1
        if (dat['sex'] > axis_lim[1]).sum() > 1:
            axis_lim[1] = max(dat['sex'])*1.05
            k=-1
        z = np.polyfit(dat['Truth'], dat['sex'], 1)
        p = np.poly1d(z)
        plt.scatter(x = dat['Truth'], y = dat['sex'], label = sex_dic[s] +', ICC: '+str(round(icc.loc[(icc['sex']==s)&(icc['Race']=='All') & (icc['Age']=='All'),'ICC_ResSex'].sum(),3)))
        for i, txt in enumerate(dat.index):
            ax.annotate(txt, (dat['Truth'][i], dat['sex'][i]))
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
                    if len(icc.loc[(icc['Dataset']==c) & (icc['Age']==a)&(icc['Race']==r) & (icc['sex']==s),'ICC_'+seg_dict[col]])==0: continue
                    dat = dt[(dt['Dataset']==c)&(dt[c]==e)]
                    dat = dat.drop(['AgeID','Dataset','SexID','RaceID'],axis=1).groupby('State').median()
                    if (dat['Truth'] > axis_lim[1]).sum() > 1: axis_lim[1] = max(dat['Truth'])*1.05
                    if (dat[que_dict[col]] > axis_lim[1]).sum() > 1: axis_lim[1] = max(dat[que_dict[col]])*1.05
                    z = np.polyfit(dat['Truth'], dat['Proportion'], 1)
                    p = np.poly1d(z)
                    #icc_u = calculate_icc(dat)[0][0]
                    plt.scatter(x = dat['Truth'], y = dat[que_dict[col]], label = seg_dict[col] +', ICC: '+str(round(icc.loc[(icc['Dataset']==c) & (icc['Age']==a)&(icc['Race']==r) & (icc['sex']==s),'ICC_'+seg_dict[col]].values[0],3)), color = colors[c])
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
    alls = [c for c in ['sex','Age','Race'] if c!=col]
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
    
#reza_figures(st,'sex')