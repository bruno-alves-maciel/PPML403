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

ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']

df = pd.read_csv(ROOT_DIR+ r'Input/2021_only.csv',index_col=0)

df = df[ss_vars]
df.reset_index(drop=True,inplace=True)
df['LGB_id'] = 0
q66_dt = df.copy()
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
q66_dt.to_csv(ROOT_DIR+r'Output/target_input.csv')
