# -*- coding: utf-8 -*-
"""
Created on Tue Oct 31 12:28:14 2023

@author: ba493
"""

import pandas as pd
import numpy as np
import os
from scipy.stats import t
from pingouin import intraclass_corr
import matplotlib.pyplot as plt
from random import choice
import zipfile

ROOT_DIR = os.getcwd() + r'/../'

def read_csv(path:str = ROOT_DIR+r'Output/', filename:str = r'partial_full'):
    with zipfile.ZipFile(path+filename+'.zip', 'r') as zip_ref:
        zip_ref.extractall(path)
    dl = pd.read_csv(path+filename+'.csv', index_col=0)
    os.remove(path+filename+'.csv')
    return dl

#dl = read_csv(filename='age_predictions')
#dl = read_csv(filename='sex_predictions_weighted')
#dl = read_csv(filename='sex_predictions_tuned_weighted')
#dl = read_csv(filename='final_target_estimates')
#dl = pd.read_csv(ROOT_DIR+'Output/target_estimates.csv',index_col=0)
dl = pd.read_csv(ROOT_DIR+'Output/target_estimates_2024_08_05_simple.csv',index_col=0)

dl['W.T'] = dl['LGB_id']*dl['weight']
est = ['General','Sex','Age', 'Race', 'Sex-Race', 'Sex-Age', 'Race-Age']
est = ['Sex','Sex-Race','Sex-Age']
est=['Sex']
for c in est: dl.loc[:,c] = dl[c]*dl['weight']
dim = ['sitecode','sex','age','race4']

st_total = pd.DataFrame(columns = dim+est+['W.T','Population'])

#General
for d in ['sitecode']:
    st = dl.groupby([d],as_index=False)[est+['W.T']].sum()
    aux = dl.groupby([d],as_index=False)['weight'].sum()
    for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
    st['Population'] = dl.groupby([d],as_index=False)[d].count()[d]
    st_all = st.copy()
    st_total = pd.concat([st_total,st_all],axis=0).reset_index(drop=True)
    dim1 = [d1 for d1 in dim if dim.index(d1) > dim.index(d)]
    for d1 in dim1:
        st = dl.groupby([d,d1],as_index=False)[est+['W.T']].sum()
        aux = dl.groupby([d,d1],as_index=False)['weight'].sum()
        for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
        st['Population'] = dl.groupby([d,d1],as_index=False)['weight'].count()['weight']
        st_total = pd.concat([st_total,st],axis=0).reset_index(drop=True)
        dim2 = [d2 for d2 in dim if dim.index(d2)>dim.index(d1)]
        for d2 in dim2:
            st = dl.groupby([d,d1,d2],as_index=False)[est+['W.T']].sum()
            aux = dl.groupby([d,d1,d2],as_index=False)['weight'].sum()
            st['Population'] = dl.groupby([d,d1,d2],as_index=False)['weight'].count()['weight']
            for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
            st_total = pd.concat([st_total,st],axis=0).reset_index(drop=True)
            dim3 = [d3 for d3 in dim if dim.index(d3)>dim.index(d2)]
            for d3 in dim3:
                st = dl.groupby([d,d1,d2,d3],as_index=False)[est+['W.T']].sum()
                aux = dl.groupby([d,d1,d2,d3],as_index=False)['weight'].sum()
                st['Population'] = dl.groupby([d,d1,d2,d3],as_index=False)['weight'].count()['weight']
                for c in est+['W.T']: st.loc[:,c] = st[c]/aux['weight']
                st_total = pd.concat([st_total,st],axis=0).reset_index(drop=True)
        
st_total = st_total.fillna('All')
st_total.reset_index(drop=True,inplace=True)
#st_total.to_csv(ROOT_DIR+r'Output/compiled_rf_data.csv')
#st_total.to_csv(ROOT_DIR+r'Output/compiled_rf_data_tuned_weighted.csv')
st_total.to_csv(ROOT_DIR+r'Output/compiled_rf_targets_2024_08_05.csv')


cols = st_total.columns[4:-2]
res = st_total.copy()
for c in cols: res.loc[:,c] = pd.to_numeric(res['W.T'])-pd.to_numeric(res[c])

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


icc.to_csv(ROOT_DIR+r'Output/icc_input_rf_general.csv')
mu.to_csv(ROOT_DIR+r'Output/mu.csv')
std.to_csv(ROOT_DIR+r'Output/std.csv')
ub.to_csv(ROOT_DIR+r'Output/ub.csv')
lb.to_csv(ROOT_DIR+r'Output/lb.csv')
st_total.reset_index(drop=True,inplace=True)
st_total.to_csv(ROOT_DIR+r'Output/st_total_rf.csv')
