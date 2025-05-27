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
from scipy.stats import t
from pingouin import intraclass_corr
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import zipfile
from random import choice
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import seaborn as sns

ROOT_DIR = os.getcwd() + r'/../'
ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']
n_boots = 1

def resample(df: pd.DataFrame()):
    cdp = pd.DataFrame(columns = df.columns)
    for i in range(len(df)):
        dfs = df.groupby(['PSU'],as_index=False)['weight'].sum()
        rpsu = dfs.sample(weights = 'weight').loc[:,'PSU'].values[0]
        dfs = df.loc[df['PSU']==rpsu,['stratum','weight']].groupby(['stratum'],as_index=False)['weight'].sum()
        ssu = dfs.sample(weights = 'weight').loc[:,'stratum'].values[0]
        cdp = pd.concat([cdp,df.loc[(df['PSU']==rpsu)&(df['stratum']==ssu),:].sample(weights='weight')],axis=0)

    return cdp

def gen_loo_preds_for_state(state:str,
                            X: pd.DataFrame,
                            y: pd.Series(),
                            dt: pd.Series(), weights:pd.Series, args):
    # Filter data to leave out the state we are going to make LOO predictions for.
      # This ensures no data from this state is used for training the model.
      #Try MD, sex==2
      
      ex = [s for s in targets if s !=state]
      X = X[~dt.isin(ex).values].reset_index(drop=True)
      y = y[~dt.isin(ex).values].reset_index(drop=True)
      weights = weights[~dt.isin(ex).values].reset_index(drop=True)
      dt = dt[~dt.isin(ex).values].reset_index(drop=True)
      X_filtered = X[dt.values != state].reset_index(drop=True)
      Y_filtered = y[dt.values != state].reset_index(drop=True)
      weights = weights[dt.values != state].reset_index(drop=True)
      
      
      if len(X_filtered) == 0:
          return len(X[dt.values == state])*[0]
      #clf = RandomForestQuantileRegressor(**args, n_jobs=-1, random_state = 13, verbose=1)
      clf = RandomForestClassifier(**args, n_jobs=-1, random_state = 13, verbose=1)
    
      clf.fit(X_filtered,Y_filtered, sample_weight = weights)
      #clf.fit(X_filtered,Y_filtered)
      
      for i in range(n_boots):
          X_test = resample(X[dt.values == state])
      
          y_p = clf.predict_proba(X[dt.values == state])[:,1]
          
          y_l = clf.predict_proba(X[dt.values == state],quantile=.025)[:,1]
          y_h = clf.predict_proba(X[dt.values == state],quantile=.975)[:,1]
          
          
      
      del(clf,X,y,dt,X_filtered,Y_filtered)
      return y_p, y_l, y_h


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

def create_estimates():        
    dl = read_csv(filename='target_input').drop(['q65','q65_is_missing'],axis=1)
    
    dl.loc[dl['age']<3, 'age'] = 3
    
    sample_states = dl.loc[~dl['sitecode'].isin(targets),'sitecode'].drop_duplicates().sample(5)
    #sample_states = dl.loc[~dl['sitecode'].isin(targets),'sitecode'].drop_duplicates()
    
    dl['Sex']=0.0
    
    col = dl.columns[~dl.map(type).eq(str).any()]
    
    col = [c for c in col if (dl[c]%1).sum()!=0]
    
    for c in col:
        dl[c] = pd.to_numeric(dl[c])
        
    #{'n_estimators': 150, 'max_depth': 14, 'min_samples_split': 15, 'max_features': 232, 'bootstrap': True}
    
    bdf = pd.DataFrame(columns=list(dl.columns)+['Boot'])
    
    for x in pd.unique(dl['sex']):       #Sex
        dl_x = dl[dl['sex']==x].drop(['Sex'],axis=1)
        X_o = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id'],axis=1)
        y_o = dl_x['LGB_id']
        w_o = dl_x['weight']
        
        if x == 1:
            #args = {'n_estimators': 200, 'max_depth': 16, 'min_samples_split': 15, 'max_features': 168, 'bootstrap': False}
            args = {'n_estimators': 150, 'max_depth': 14, 'min_samples_split': 15, 'max_features': int(len(X_o.columns)/3), 'bootstrap': True}
        else:
            args = {'n_estimators': 100, 'max_depth': 14, 'min_samples_split': 10, 'max_features': 169, 'bootstrap': True}
    
        cont_X = dl_x[col[1:]]
        cont_X['Index'] = dl_x.index
        cont_X[ids] = dl_x.loc[:,ids]
        ohe = OneHotEncoder(dtype=bool,sparse_output=False)
        s_X = ohe.fit_transform(X_o.drop(col[1:],axis=1).reset_index(drop=True))
        X_o = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
        X_o = pd.concat([X_o.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1).reset_index(drop=True)
        
        dt_o=dl_x['sitecode']
        X = X_o.loc[~dt_o.isin(targets).values,list(X_o.columns[~X_o.columns.isin(ids)])].drop(['Index'],axis=1).reset_index(drop=True)
        y = y_o[~dt_o.isin(targets).values].reset_index(drop=True)
        weights = w_o[~dt_o.isin(targets).values].reset_index(drop=True)
        dt = dt_o[~dt_o.isin(targets).values].reset_index(drop=True)
        
        clf = RandomForestClassifier(**args, n_jobs=-1, verbose=1)
        
        clf.fit(X,y, sample_weight = weights)
        
        for i in range(n_boots):
            for state in sample_states:
                
                X = resample(X_o[X_o['sitecode'].values == state])
                bd = dl_x.loc[X['Index']]
                bd.loc[:,'Sex'] = clf.predict_proba(X[X.columns[~X.columns.isin(ids)]].drop(['Index'],axis=1))[:,1]
                bd['Boot'] = i
                bdf = pd.concat([bdf,bd],axis=0).reset_index(drop=True)
            bdf.to_csv(ROOT_DIR+f'Output/Partial/bdf_2024_09_30_joined.csv')
    bdf.to_csv(ROOT_DIR+r'Output/target_estimates_2024_11_16_joined.csv')
    return

create_estimates()

def analyze_ci(bdf:pd.DataFrame() = pd.read_csv(ROOT_DIR+r'Output/target_estimates_2024_11_16_joined.csv', index_col=0)):
    bdf['E.W'] = bdf['Sex'].multiply(bdf['weight'])
    bdf['T.W'] = bdf['LGB_id'].multiply(bdf['weight'])
    bd = bdf.groupby(['sitecode','Boot'],as_index=False)[['E.W','T.W','weight']].sum()
    bd['Sex'] = bd['E.W'].divide(bd['weight'])
    bd['LGB_id'] = bd['T.W'].divide(bd['weight'])
    sb = bd.groupby(['sitecode'],as_index=False)['Sex'].quantile(.025)
    sb['S.Median'] = bd.groupby(['sitecode'])['Sex'].quantile(.5).values
    sb['S.UL'] = bd.groupby(['sitecode'])['Sex'].quantile(.975).values
    bd['Err'] = (bd['Sex']-bd['LGB_id'])
    sb['MeanErr'] = bd.groupby(['sitecode'])['Err'].mean().values
    return sb

analyze_ci()    
    
def make_boxplot(sb:pd.Dataframe):
    df_m = sb.melt(id_vars=['sitecode'], value_vars=['Sex', 'S.Median', 'S.UL'], 
                    var_name='Interval', value_name='Proportion')
    df_m['Dataset'] = 'Boot'
    df = pd.read_csv(ROOT_DIR+r'Output/2024_07_25_confidence_intervals.csv', index_col=0)
    df = df[df['sitecode'].isin(pd.unique(df_m['sitecode']))]
    df['Dataset'] = 'Normal'
    df_m.loc[df_m['Interval']=='Sex','Interval'] = "L.B"
    df_m.loc[df_m['Interval']=='S.UL','Interval'] = "U.B"
    dff = df.melt(id_vars=['Dataset','sitecode'], value_vars=['L.B', 'Estimate', 'U.B'], 
                    var_name='Interval', value_name='Proportion')
    dff.loc[dff['Interval']=='Estimate','Interval'] = "S.Median"
    dt = pd.concat([df_m,dff],axis=0).reset_index(drop=True)
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='sitecode', y='Proportion', hue = 'Dataset', data=dt)
    plt.title('Boxplot of 95% Interval Proportions for Different Locations')
    plt.xlabel('Location')
    plt.ylabel('Proportion')
    plt.savefig(ROOT_DIR+r'Figures/boxplot_proportions_all.png')
    plt.close()
    return

make_boxplot(analyze_ci())

#Returns number of weighted individuals in sample nationally and the state median
def group_demography(dl:pd.DataFrame(), categories:list = [], option:str = 'median'):
    #national = dl.groupby(categories,as_index=False)['weight'].count()
    national = dl[dl[categories[0]+'_is_missing']==0].groupby(categories,as_index=False)['weight'].count()
    national['Percent'] = national['weight'].values/dl['weight'].count()
    
    #state_med = dl.groupby(['sitecode']+categories,as_index=False)['weight'].count()
    state_med = dl[dl[categories[0]+'_is_missing']==0].groupby(['sitecode']+categories,as_index=False)['weight'].count()
    sm = dl.groupby(['sitecode']+categories,as_index=False)['weight'].count()
    state_med_w = sm.groupby(['sitecode'],as_index=False)['weight'].sum()
    state_med['Percent']=0
    for s in pd.unique(state_med['sitecode']):
        state_med.loc[state_med['sitecode']==s,'Percent'] = state_med.loc[state_med['sitecode']==s,'weight'].values/state_med_w.loc[state_med_w['sitecode']==s,'weight'].values
    state_med = state_med.groupby(categories,as_index=False)[['weight','Percent']].agg(option)
    return national, state_med

df = read_csv(filename='target_input').drop(['q65','q65_is_missing'],axis=1)
#nat, sta = group_demography(df, ['sex_is_missing'])
#nat, sta = group_demography(df, ['race4_is_missing'])
#nat, sta = group_demography(df, ['age_is_missing'])
nat, sta = group_demography(df, ['sex'])
nat, sta = group_demography(df, ['race4'])
nat, sta = group_demography(df, ['age'])
print('a')

def calculate_sizes():
    dl = read_csv(filename='target_input').drop(['q65','q65_is_missing'],axis=1)
    
    dl.loc[dl['age']<3, 'age'] = 3
    
    col = dl.columns[~dl.map(type).eq(str).any()]
    
    col = [c for c in col if (dl[c]%1).sum()!=0]
    
    for c in col:
        dl[c] = pd.to_numeric(dl[c])
    
    sex = dl.groupby(['sex'],as_index=False)['weight'].sum()
    sex['Percent'] = sex['weight'].values/dl['weight'].sum()
    
    sex_s = dl.groupby(['sitecode','sex'],as_index=False)['weight'].sum()
    sex_sw = sex_s.groupby(['sitecode'],as_index=False)['weight'].sum()
    sex_s['Percent']=0
    for s in pd.unique(sex_s['sitecode']):
        sex_s.loc[sex_s['sitecode']==s,'Percent'] = sex_s.loc[sex_s['sitecode']==s,'weight'].values/sex_sw.loc[sex_sw['sitecode']==s,'weight'].values
    sex_s = sex_s.groupby(['sex'],as_index=False)[['weight','Percent']].median()
    
    race = dl.groupby(['race4'],as_index=False)['weight'].sum()
    race['Percent'] = race['weight'].values/dl['weight'].sum()
    
    race_s = dl.groupby(['sitecode','race4'],as_index=False)['weight'].sum()
    race_sw = race_s.groupby(['sitecode'],as_index=False)['weight'].sum()
    race_s['Percent']=0
    for s in pd.unique(race_s['sitecode']):
        race_s.loc[race_s['sitecode']==s,'Percent'] = race_s.loc[race_s['sitecode']==s,'weight'].values/race_sw.loc[race_sw['sitecode']==s,'weight'].values
    race_s = race_s.groupby(['race4'],as_index=False)[['weight','Percent']].median()
    
    age = dl.groupby(['age'],as_index=False)['weight'].sum()
    age['Percent'] = age['weight'].values/dl['weight'].sum()
    
    age_s = dl.groupby(['sitecode','age'],as_index=False)['weight'].sum()
    age_sw = age_s.groupby(['sitecode'],as_index=False)['weight'].sum()
    age_s['Percent']=0
    for s in pd.unique(age_s['sitecode']):
        age_s.loc[age_s['sitecode']==s,'Percent'] = age_s.loc[age_s['sitecode']==s,'weight'].values/age_sw.loc[age_sw['sitecode']==s,'weight'].values
    age_s = age_s.groupby(['age'],as_index=False)[['weight','Percent']].median()
    
#'''    
def grouping(dl2: pd.DataFrame(), group,x='All',r='All',a='All'):
    dll = dl2.groupby(group,as_index=False)[['weight','Estimate','W.T']].sum()
    dll['Estimate'] = dll['Estimate']/dll['weight'].values
    dll['Truth'] = dll['W.T']/dll['weight'].values
    dll['Sex'] = x
    dll['Race'] = r
    dll['Age'] = a
    dll['Population'] = dl2.groupby(group)['weight'].count().values
    dll.rename({'sitecode':'State'},axis=1,inplace=True)
    return dll[['State','Sex','Race','Age','Estimate','Truth','Population']]

def compile_estimates(name:str = 'target_estimates'):
    dl=pd.read_csv(ROOT_DIR+r'Output/'+name+'.csv',index_col=0)

    col = dl.columns[~dl.map(type).eq(str).any()]
    col = [c for c in col if (dl[c]%1).sum()!=0][:-4]
    
    dl.loc[:,'Estimate']=dl['Sex']*dl['weight'].values
    dl['W.T'] = dl['LGB_id']*dl['weight'].values
    
    dt = pd.DataFrame(columns = ['State','Sex','Race','Age','Estimate','Truth','Population'])
    
    dt = pd.concat([dt,grouping(dl,['sitecode'])],axis=0,ignore_index=True).reset_index(drop=True)
    
    for x in pd.unique(dl['sex']):
        dt = pd.concat([dt,grouping(dl[dl['sex']==x],['sitecode','sex'],x)],axis=0,ignore_index=True).reset_index(drop=True)
        for r in pd.unique(dl.loc[dl['sex']==x,'race4']):
            dt2 = dl.loc[(dl['sex']==x)&(dl['race4']==r),:]
            dt = pd.concat([dt,grouping(dt2,['sitecode','sex','race4'],x,r)],axis=0,ignore_index=True).reset_index(drop=True)
            for a in pd.unique(dt2['age']):
                dt3 = dt2.loc[(dt2['age']==a),:]
                dt = pd.concat([dt,grouping(dt3,['sitecode','sex','race4','age'],x,r,a)],axis=0,ignore_index=True).reset_index(drop=True)
        for a in pd.unique(dl.loc[dl['sex']==x,'age']):
            dt2 = dl.loc[(dl['sex']==x)&(dl['age']==a),:]
            dt = pd.concat([dt,grouping(dt2,['sitecode','sex','age'],x,a=a)],axis=0,ignore_index=True).reset_index(drop=True)
    for r in pd.unique(dl['race4']):
        dt1 = dl[dl['race4']==r]
        dt = pd.concat([dt,grouping(dt1,['sitecode','race4'],r=r)],axis=0,ignore_index=True).reset_index(drop=True)
        for a in pd.unique(dt1['age']):
            dt3 = dt1.loc[(dt1['age']==a),:]
            dt = pd.concat([dt,grouping(dt3,['sitecode','race4','age'],r=r,a=a)],axis=0,ignore_index=True).reset_index(drop=True)
    for a in pd.unique(dl['age']):
        dt1 = dl[dl['age']==a]
        dt = pd.concat([dt,grouping(dt1,['sitecode','age'],a=a)],axis=0,ignore_index=True).reset_index(drop=True)
    dt.to_csv(ROOT_DIR+r'Output/final_target_estimates_2024_08_05.csv')
    return

#'''
    
compile_estimates('target_estimates_2024_08_05_simple')

def compile_medians():
    dl=read_csv(path = ROOT_DIR+r'Input/', filename = 'temp21')

    col = dl.columns[~dl.applymap(type).eq(str).any()]
    col = [c for c in col if (dl[c]%1).sum()!=0][:-4]
    
    dl.loc[dl['age']<3,'age'] = 3
    
    dl.loc[:,'Estimate']=dl['LGB_id']*dl['weight'].values
    
    dt1 = dl.groupby(['sitecode']).sum()
    dt = pd.DataFrame([['All','All','All',(dt1['Estimate']/dt1['weight'].values).median()]],columns = ['Sex','Race','Age','Estimate'])
    
    dtx = dl.groupby(['sitecode','sex'],as_index=False).sum()
    dtr = dl.groupby(['sitecode','race4'],as_index=False).sum()
    dta = dl.groupby(['sitecode','age'],as_index=False).sum()
    dtxr = dl.groupby(['sitecode','sex','race4'],as_index=False).sum()
    dtxa = dl.groupby(['sitecode','sex','age'],as_index=False).sum()
    dtxra = dl.groupby(['sitecode','sex','race4','age'],as_index=False).sum()
    dtra = dl.groupby(['sitecode','race4','age'],as_index=False).sum()
    
    for x in pd.unique(dtx['sex']):
        dt1 = dtx[dtx['sex']==x]
        dtt = pd.DataFrame([[x,'All','All',(dt1['Estimate']/dt1['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
        dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
        for r in pd.unique(dtxr.loc[dtxr['sex']==x,'race4']):
            dt2 = dtxr.loc[(dtxr['sex']==x)&(dtxr['race4']==r),:]
            dtt = pd.DataFrame([[x,r,'All',(dt2['Estimate']/dt2['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
            dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
            for a in pd.unique(dtxra['age']):
                dt3 = dtxra.loc[(dtxra['sex']==x)&(dtxra['race4']==r)&(dtxra['age']==a),:]
                dtt = pd.DataFrame([[x,r,a,(dt3['Estimate']/dt3['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
                dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
        for a in pd.unique(dtxa.loc[dtxa['sex']==x,'age']):
            dt2 = dtxa.loc[(dtxa['sex']==x)&(dtxa['age']==a),:]
            dtt = pd.DataFrame([[x,'All',a,(dt2['Estimate']/dt2['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
            dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
    for r in pd.unique(dtr['race4']):
        dt1 = dtr[dtr['race4']==r]
        dtt = pd.DataFrame([['All',r,'All',(dt1['Estimate']/dt1['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
        dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
        for a in pd.unique(dtra['age']):
            dt3 = dtra.loc[(dtra['age']==a),:]
            dtt = pd.DataFrame([['All',r,a,(dt3['Estimate']/dt3['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
            dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
    for a in pd.unique(dta['age']):
        dt1 = dta[dta['age']==a]
        dtt = pd.DataFrame([['All','All',a,(dt1['Estimate']/dt1['weight'].values).median()]], columns = ['Sex','Race','Age','Estimate'])
        dt = pd.concat([dt,dtt], axis=0,ignore_index=True)
    dt.to_csv(ROOT_DIR+r'Output/final_target_benchmark.csv')
    return

#compile_benchmark()

def gen_loo_bench_for_state(state:str,
                            X: pd.DataFrame,
                            y: pd.Series(),
                            dt: pd.Series(), weights:pd.Series):
    # Filter data to leave out the state we are going to make LOO predictions for.
      # This ensures no data from this state is used for training the model.
      #Try MD, sex==2
      
      
      X_filtered = X[dt.values != state]
      Y_filtered = y[dt.values != state]
      weights = weights[dt.values != state]
      
      if (len(X_filtered) == 0) | (len(X[dt.values == state]) == 0):
          return len(X[dt.values == state])*[0]
      
      clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=int(10e5)))
    
      clf.fit(X_filtered,Y_filtered)
      y_p = clf.predict_proba(X[dt.values == state])
      
      if len(y_p) <= 1: return [0]
      try: y_p = [x[1] for x in y_p]
      except: return len(X[dt.values == state])*[0]
      del(clf,X,y,dt,X_filtered,Y_filtered)
      return y_p

def create_benchmark():        
    dl = read_csv(filename = 'target_input')
    
    dl.loc[dl['age']<3, 'age'] = 3
    
    col = dl.columns[~dl.applymap(type).eq(str).any()]
    
    col = [c for c in col if (dl[c]%1).sum()!=0]
    
    for c in col:
        dl[c] = pd.to_numeric(dl[c])
        
    for x in pd.unique(dl['sex']):       #Sex
        dl_x = dl[dl['sex']==x]
        X = dl_x[dl_x.columns[~dl_x.columns.isin(ids)]].drop(['LGB_id','q65','q65_is_missing','q64','q64_is_missing'],axis=1)
        y = dl_x['LGB_id']
        w = dl_x['weight']
        
        cont_X = dl_x[col[1:]]
        ohe = OneHotEncoder(dtype=bool,sparse_output=False)
        s_X = ohe.fit_transform(X.drop(col[1:],axis=1))
        X = pd.DataFrame(s_X,columns = ohe.get_feature_names_out())
        X = pd.concat([X.reset_index(drop=True),cont_X.reset_index(drop=True)],axis=1)
        for state in pd.unique(dl_x.loc[dl_x['sitecode'].isin(targets),'sitecode']):
            if len(dl[(dl['sex']==x)&(dl['sitecode']==state)]) > 0: dl.loc[(dl['sex']==x)&(dl['sitecode']==state),'Sex'] = gen_loo_bench_for_state(state, X, y, dl_x['sitecode'],w)
        dl.to_csv(ROOT_DIR+r'Output/target_benchmarks.csv')

#create_benchmark()

def compile_benchmark():
    dl=read_csv(filename='target_benchmarks')

    col = dl.columns[~dl.applymap(type).eq(str).any()]
    col = [c for c in col if (dl[c]%1).sum()!=0][:-4]
    
    dl = dl[dl['sitecode'].isin(targets)]
    
    dl.loc[:,'Estimate']=dl['Sex']*dl['weight'].values
    
    dt = pd.DataFrame(columns = ['State','Sex','Race','Age','Estimate','Population'])
    
    dt = pd.concat([dt,grouping(dl,['sitecode'])],axis=0,ignore_index=True).reset_index(drop=True)
    
    for x in pd.unique(dl['sex']):
        dt = pd.concat([dt,grouping(dl[dl['sex']==x],['sitecode','sex'],x)],axis=0,ignore_index=True).reset_index(drop=True)
        for r in pd.unique(dl.loc[dl['sex']==x,'race4']):
            dt2 = dl.loc[(dl['sex']==x)&(dl['race4']==r),:]
            dt = pd.concat([dt,grouping(dt2,['sitecode','sex','race4'],x,r)],axis=0,ignore_index=True).reset_index(drop=True)
            for a in pd.unique(dt2['age']):
                dt3 = dt2.loc[(dt2['age']==a),:]
                dt = pd.concat([dt,grouping(dt3,['sitecode','sex','race4','age'],x,r,a)],axis=0,ignore_index=True).reset_index(drop=True)
        for a in pd.unique(dl.loc[dl['sex']==x,'age']):
            dt2 = dl.loc[(dl['sex']==x)&(dl['age']==a),:]
            dt = pd.concat([dt,grouping(dt2,['sitecode','sex','age'],x,a=a)],axis=0,ignore_index=True).reset_index(drop=True)
    for r in pd.unique(dl['race4']):
        dt1 = dl[dl['race4']==r]
        dt = pd.concat([dt,grouping(dt1,['sitecode','race4'],r=r)],axis=0,ignore_index=True).reset_index(drop=True)
        for a in pd.unique(dt1['age']):
            dt3 = dt1.loc[(dt1['age']==a),:]
            dt = pd.concat([dt,grouping(dt3,['sitecode','race4','age'],r=r,a=a)],axis=0,ignore_index=True).reset_index(drop=True)
    for a in pd.unique(dl['age']):
        dt1 = dl[dl['age']==a]
        dt = pd.concat([dt,grouping(dt1,['sitecode','age'],a=a)],axis=0,ignore_index=True).reset_index(drop=True)
    dt.to_csv(ROOT_DIR+r'Output/final_target_benchmarks.csv')
    return dt

compile_benchmark()