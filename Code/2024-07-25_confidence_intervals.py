# -*- coding: utf-8 -*-
"""
Created on Wed Mar  6 14:45:50 2024

@author: ba493
"""

import zipfile
import pandas as pd
import os
import matplotlib.pyplot as plt
import pingouin as pg
from scipy.stats import sem
from scipy.stats import t
import numpy as np

ROOT_DIR = os.getcwd() + r'/../'

ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']

#Partial full is actually RF
def read_csv(path:str = ROOT_DIR+r'Output/', filename:str = r'complete-dl'):
    with zipfile.ZipFile(path+filename+'.zip', 'r') as zip_ref:
        zip_ref.extractall(path)
    dl = pd.read_csv(path+filename+'.csv', index_col=0)
    os.remove(path+filename+'.csv')
    return dl

#dl = read_csv()
#dl = read_csv(path = ROOT_DIR+r'Output/', filename='logit-est')


def confidence_interval(data):
    mean = data.mean()
    std = data.std()
    n = len(data)
    dof = n - 1
    t_value = t.ppf(0.95, dof)  # 95% confidence interval
    margin_error = t_value * (std / np.sqrt(n))
    return [mean - margin_error, mean + margin_error]

  
def ICC(dll:pd.DataFrame()):
    dt=dll.copy()
    dll['Type'] = 'Estimates'
    dt.loc[:,'Estimate'] = dt['Truth'].values
    dt.loc[:,'Type'] = 'Truth'
    dt = pd.concat([dt,dll],axis=0)
    dt.reset_index(drop=True,inplace=True)
    return pg.intraclass_corr(dt, targets='sitecode',raters='Type',ratings='Estimate').iloc[5,2]


#Normality assumption
#   General: Shapiro-p=.205
#   1st-Level: 
def CI(dt:pd.DataFrame()):
    dt['CI'] = [[dt.loc[i,'CI'][0]/dt.loc[i,'WW'],dt.loc[i,'CI'][1]/dt.loc[i,'WW']] for i in dt.index]
    dt['Within'] = [0 if (dt.loc[i,'Estimate'] < dt.loc[i,'CI'][0]) | (dt.loc[i,'Estimate'] > dt.loc[i,'CI'][1]) else 1 for i in dt.index]
    return dt['Within'].mean()

def Loss(dl:pd.DataFrame(),group:list, model:str='General'):
    dl.loc[:,'Truth']=dl.loc[:,'LGB_id']*dl['weight'].values
    dl.loc[:,'Estimate']=dl[model]*dl['weight'].values
    
    dll = dl.groupby(group,as_index=False)[['weight','Truth','Estimate']].sum()
    dll['W.Estimate'] = dll['Estimate'].values
    dll['Truth'] = dll['Truth']/dll['weight'].values
    dll['Estimate'] = dll['Estimate']/dll['weight'].values
    
    #icc = ICC(dll.copy())
    #mape =  MAPE(dll.copy())
    
    dll['CI'] = dl.groupby(group)['Estimate'].agg(confidence_interval).values
    dll['WW'] = dl.groupby(group)['weight'].mean().values
    
    ci = CI(dll.copy())
    dll['CI/W'] = [[dll.loc[i,'CI'][0]/dll.loc[i,'WW'],dll.loc[i,'CI'][1]/dll.loc[i,'WW']] for i in dll.index]
    dll['L.B'] = [dll.loc[i,'CI/W'][0] for i in dll.index]
    dll['U.B'] = [dll.loc[i,'CI/W'][1] for i in dll.index]
    
    we = dll['weight'].median()
    pop = dl.groupby(group)['weight'].count().median()
    return ci, we, pop
    #return icc, mape, ci, we, pop

def create_R_input(dl:pd.DataFrame() = read_csv(filename=r'target_estimates_2024_07_23_simple')):
    
    dl['W.T'] = dl['LGB_id']*dl['weight']
    est=['Sex']
    for c in est: dl.loc[:,c] = dl[c]*dl['weight']
    dim = ['sitecode','sex','age','race4']

    st_total = pd.DataFrame(columns = dim+est+['W.T','Population'])
    
    for d in ['sitecode']:
        st = dl.groupby([d],as_index=False)[est+['W.T']].sum()
        aux = dl.groupby([d],as_index=False)['weight'].sum()
        st['Population'] = dl.groupby([d],as_index=False)[d].count()[d]
        aux2 = dl.groupby([d])[est].agg(confidence_interval)
        st[['L.B','U.B']] = pd.DataFrame([aux2.loc[i,est][0] for i in aux2.index])
        for c in est+['W.T','L.B','U.B']: st.loc[:,c] = st[c]/aux['weight']
        for c in ['L.B','U.B']: st.loc[:,c] = st[c]*st['Population']
        st_all = st.copy()
        st_total = pd.concat([st_total,st_all],axis=0).reset_index(drop=True)
        dim1 = [d1 for d1 in dim if dim.index(d1) > dim.index(d)]
        for d1 in dim1:
            st = dl.groupby([d,d1],as_index=False)[est+['W.T']].sum()
            aux = dl.groupby([d,d1],as_index=False)['weight'].sum()
            st['Population'] = dl.groupby([d,d1],as_index=False)['weight'].count()['weight']
            aux2 = dl.groupby([d,d1])[est].agg(confidence_interval)
            st[['L.B','U.B']] = pd.DataFrame([aux2.loc[i,est][0] for i in aux2.index])
            for c in est+['W.T','L.B','U.B']: st.loc[:,c] = st[c]/aux['weight']
            for c in ['L.B','U.B']: st.loc[:,c] = st[c]*st['Population']
            st_total = pd.concat([st_total,st],axis=0).reset_index(drop=True)
            dim2 = [d2 for d2 in dim if dim.index(d2)>dim.index(d1)]
            for d2 in dim2:
                st = dl.groupby([d,d1,d2],as_index=False)[est+['W.T']].sum()
                aux = dl.groupby([d,d1,d2],as_index=False)['weight'].sum()
                st['Population'] = dl.groupby([d,d1,d2],as_index=False)['weight'].count()['weight']
                aux2 = dl.groupby([d,d1,d2])[est].agg(confidence_interval)
                st[['L.B','U.B']] = pd.DataFrame([aux2.loc[i,est][0] for i in aux2.index])
                for c in est+['W.T','L.B','U.B']: st.loc[:,c] = st[c]/aux['weight']
                for c in ['L.B','U.B']: st.loc[:,c] = st[c]*st['Population']
                st_total = pd.concat([st_total,st],axis=0).reset_index(drop=True)
                dim3 = [d3 for d3 in dim if dim.index(d3)>dim.index(d2)]
                for d3 in dim3:
                    st = dl.groupby([d,d1,d2,d3],as_index=False)[est+['W.T']].sum()
                    aux = dl.groupby([d,d1,d2,d3],as_index=False)['weight'].sum()
                    st['Population'] = dl.groupby([d,d1,d2,d3],as_index=False)['weight'].count()['weight']
                    aux2 = dl.groupby([d,d1,d2,d3])[est].agg(confidence_interval)
                    st[['L.B','U.B']] = pd.DataFrame([aux2.loc[i,est][0] for i in aux2.index])
                    for c in est+['W.T','L.B','U.B']: st.loc[:,c] = st[c]/aux['weight']
                    for c in ['L.B','U.B']: st.loc[:,c] = st[c]*st['Population']
                    st_total = pd.concat([st_total,st],axis=0).reset_index(drop=True)
            
    st_total = st_total.fillna('All')
    st_total.reset_index(drop=True,inplace=True)
    #st_total.to_csv(ROOT_DIR+r'Output/compiled_rf_data.csv')
    #st_total.to_csv(ROOT_DIR+r'Output/compiled_rf_data_tuned_weighted.csv')
    st_total.to_csv(ROOT_DIR+r'Output/2024_07_25_compiled_targets.csv')

create_R_input()
    
def compile_rf_metrics(dl:pd.DataFrame(), model:str):
    col = dl.columns[~dl.map(type).eq(str).any()]
    col = [c for c in col if (dl[c]%1).sum()!=0]
    for c in col:
        dl[c] = pd.to_numeric(dl[c])
        
    dl.loc[dl['age']<3,'age']=3
    dl.reset_index(inplace=True,drop=True)

    #Loss calculations
    Metrics_g = pd.DataFrame([Loss(dl.copy(),['sitecode'],model)],columns=['ICC','MAPE','CI','W.Population','Population'])
    Metrics_x = pd.DataFrame(columns=['Sex','Metrics'])
    for x in pd.unique(dl['sex']):
        Metrics_x = pd.concat([Metrics_x,pd.DataFrame([[x,Loss(dl[dl['sex']==x],['sitecode','sex'],model)]],columns = ['Sex','Metrics'])],axis=0)
    Metrics_r = pd.DataFrame(columns=['Race','Metrics'])
    for r in pd.unique(dl['race4']):
        Metrics_r = pd.concat([Metrics_r,pd.DataFrame([[r,Loss(dl[dl['race4']==r],['sitecode','race4'],model)]],columns = ['Race','Metrics'])],axis=0)
    Metrics_a = pd.DataFrame(columns=['Age','Metrics'])
    for a in pd.unique(dl['age']):
        Metrics_a = pd.concat([Metrics_a,pd.DataFrame([[a,Loss(dl[dl['age']==a],['sitecode','age'],model)]],columns = ['Age','Metrics'])],axis=0)
    Metrics_xr = pd.DataFrame(columns=['Sex',"Race",'Metrics'])
    Metrics_xa = pd.DataFrame(columns=['Sex',"Age",'Metrics'])
    for x in pd.unique(dl['sex']):
        for r in pd.unique(dl['race4']):
            Metrics_xr = pd.concat([Metrics_xr,pd.DataFrame([[x,r,Loss(dl[(dl['sex']==x) & (dl['race4']==r)],['sitecode','sex','race4'],model)]],columns = ['Sex','Race','Metrics'])],axis=0)
        for a in pd.unique(dl['age']):
            Metrics_xa = pd.concat([Metrics_xa,pd.DataFrame([[x,a,Loss(dl[(dl['sex']==x) & (dl['age']==a)],['sitecode','sex','age'],model)]],columns = ['Sex','Age','Metrics'])],axis=0)
    Metrics_ra = pd.DataFrame(columns=['Race',"Age",'Metrics'])
    Metrics_xra = pd.DataFrame(columns=['Sex','Race',"Age",'Metrics'])
    for r in pd.unique(dl['race4']):
        for a in pd.unique(dl['age']):
            Metrics_ra = pd.concat([Metrics_ra,pd.DataFrame([[r,a,Loss(dl[(dl['race4']==r) & (dl['age']==a)],['sitecode','race4','age'],model)]],columns = ['Race','Age','Metrics'])],axis=0)
            for x in pd.unique(dl['sex']):
                Metrics_xra = pd.concat([Metrics_xra,pd.DataFrame([[x,r,a,Loss(dl[(dl['sex']==x)&(dl['race4']==r) & (dl['age']==a)],['sitecode','sex','race4','age'],model)]],columns = ['Sex','Race','Age','Metrics'])],axis=0)

    metrics = pd.concat([Metrics_x,Metrics_r,Metrics_a,Metrics_xr,Metrics_xa,Metrics_ra,Metrics_xra], axis=0).reset_index(drop=True).fillna('All')
    metrics[['ICC','MAPE','CI','W.Population','Population']] = pd.DataFrame(metrics['Metrics'].tolist(), index=metrics.index)
    metrics = pd.concat([metrics.drop(['Metrics'],axis=1),Metrics_g],axis=0).reset_index(drop=True).fillna('All')
    metrics['Model'] = model+'_RF'
    return metrics


metrics = compile_rf_metrics(read_csv(filename=r'target_estimates_2024_07_23_simple'),'Sex')
#metrics = compile_rf_metrics(pd.read_csv(ROOT_DIR+'Output/sex_predictions_noq64.csv',index_col=0),'Sex')

r'''
metrics = compile_rf_metrics(read_csv(path = ROOT_DIR+r'Output/', filename='partial_full'), model = 'General')
metrics = pd.concat([metrics, compile_rf_metrics(read_csv(path=ROOT_DIR+'Output/',filename='sex_predictions'),'Sex')],axis=0)
metrics = pd.concat([metrics, compile_rf_metrics(read_csv(path=ROOT_DIR+'Output/',filename='race_predictions'),'Race')],axis=0)
metrics = pd.concat([metrics, compile_rf_metrics(read_csv(path=ROOT_DIR+'Output/',filename='age_predictions'),'Age')],axis=0)
metrics = pd.concat([metrics, compile_rf_metrics(read_csv(path=ROOT_DIR+'Output/',filename='age_predictions'),'Sex-Race')],axis=0)
metrics = pd.concat([metrics, compile_rf_metrics(read_csv(path=ROOT_DIR+'Output/',filename='age_predictions'),'Sex-Age')],axis=0)
metrics = pd.concat([metrics, compile_rf_metrics(read_csv(path=ROOT_DIR+'Output/',filename='age_predictions'),'Race-Age')],axis=0)
'''

#metrics.to_csv(ROOT_DIR+r'Output/logit_benchmark_metrics.csv')
metrics.to_csv(ROOT_DIR+r'Output/2024_07_25_rf_metrics.csv')
metrics.to_csv(ROOT_DIR+r'Output/rf_metrics.csv')