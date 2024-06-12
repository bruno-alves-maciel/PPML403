# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 10:34:26 2024

@author: ba493
"""

import matplotlib.pyplot as plt
import os
import pandas as pd

ROOT_DIR = os.getcwd() + r'/../'

ids = ['sitecode','weight','stratum','PSU']
mod_vars = ['age', 'sex', 'grade', 'race4', 'race7', 'stheight', 'stweight', 'bmi', 'bmipct', 'qnobese','qnowt','q8', 'q9', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34', 'q35', 'q36', 'q37', 'q38', 'q39', 'q40', 'q41', 'q42', 'q43', 'q44', 'q45', 'q46', 'q47', 'q48', 'q49', 'q50', 'q51', 'q52', 'q53', 'q54', 'q55', 'q56', 'q57', 'q58', 'q59', 'q60', 'q61', 'q62', 'q63', 'q64', 'q65', 'q66', 'q67', 'q68', 'q69', 'q70', 'q71', 'q72', 'q73', 'q74', 'q75', 'q76', 'q77', 'q78', 'q79', 'q80', 'q81', 'q82', 'q83', 'q84', 'q85', 'q86', 'q87', 'qclose2people', 'qcovidpjloss', 'qcovidmenstat', 'qsportsdrink']
ss_vars = ids+mod_vars
targets = ['AL','GA','ID','LA','MT','SC','SD','TN']
models = ['G.Logit', 'G.RF', 'S.RF','R.RF','A.RF','S-R.RF','S-A.RF','R-A.RF']
#models = ['G.Logit', 'G.RF', 'S.RF','S-R.RF','S-A.RF']

logit = pd.read_csv(ROOT_DIR+r'Output/logit_benchmark_metrics.csv',index_col=0)
logit['Model'] = 'General_Logit'
#rf = pd.read_csv(ROOT_DIR+r'Output/rf_metrics.csv',index_col=0)
rf = pd.read_csv(ROOT_DIR+r'Output/rf_metrics_weighted_sex.csv',index_col=0)
#rf = pd.read_csv(ROOT_DIR+r'Output/rf_metrics_noq64.csv',index_col=0)


#icc_compare = pd.concat([logit,rf],axis=0)
icc_compare = pd.concat([logit[['Sex','Race','Age','W.Population','Population','ICC']],rf.loc[rf['Model']=='General_RF','ICC'],rf.loc[rf['Model']=='Sex_RF','ICC'],rf.loc[rf['Model']=='Race_RF','ICC'],rf.loc[rf['Model']=='Age_RF','ICC'],rf.loc[rf['Model']=='Sex-Race_RF','ICC'],rf.loc[rf['Model']=='Sex-Age_RF','ICC'],rf.loc[rf['Model']=='Race-Age_RF','ICC']],axis=1)
icc_compare.columns = list(icc_compare.columns[:-len(models)])+['ICC_'+c for c in models]
mape_compare = pd.concat([logit[['Sex','Race','Age','W.Population','Population','MAPE']],rf.loc[rf['Model']=='General_RF','MAPE'],rf.loc[rf['Model']=='Sex_RF','MAPE'],rf.loc[rf['Model']=='Race_RF','MAPE'],rf.loc[rf['Model']=='Age_RF','MAPE'],rf.loc[rf['Model']=='Sex-Race_RF','MAPE'],rf.loc[rf['Model']=='Sex-Age_RF','MAPE'],rf.loc[rf['Model']=='Race-Age_RF','MAPE']],axis=1)
mape_compare.columns = list(mape_compare.columns[:-len(models)])+['MAPE_'+c for c in models]

compiled = pd.DataFrame(columns=['Scope','Model', 'ICC','T.MAPE','M.MAPE'])

def com_calculation(lcompiled:pd.DataFrame(),scope, model:str, gen, mgen):
    com = pd.DataFrame([[scope,model,(gen['ICC_'+model]*gen['W.Population']).sum()/gen['W.Population'].sum(), (mgen['MAPE_'+model]*mgen['W.Population']).sum(),(mgen['MAPE_'+model]*mgen['W.Population']).sum()/mgen['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
    return pd.concat([lcompiled,com],axis=0).reset_index(drop=True)

def append_compiled(dl_icc:pd.DataFrame(), dl_mape:pd.DataFrame(), compiled:pd.DataFrame(), mask, scope, lind = ['General'],models = models):
    #gen = pd.concat([dl_icc.loc[mask,['W.Population','Population','ICC_Logit']],dl_icc.loc[mask,'ICC_RF_G'],dl_icc.loc[mask,'ICC_RF_S']],axis=1)
    gen = dl_icc.loc[mask,['W.Population','Population']]
    for m in models:
        gen = pd.concat([gen, dl_icc.loc[mask,'ICC_'+m]],axis=1)
    gen.index = lind

    mgen = dl_mape.loc[mask,['W.Population','Population']]
    for m in models:
        mgen = pd.concat([mgen, dl_mape.loc[mask,'MAPE_'+m]],axis=1)

    #compiled = com_calculation(compiled, scope, 'S.RF', gen, mgen)
    
    for m in models: compiled = com_calculation(compiled, scope, m, gen, mgen)
    
    return compiled


#com = pd.DataFrame([['Sex/Age','G.Logit',(sex_age['ICC_Logit']*sex_age['W.Population']).sum()/sex_age['W.Population'].sum(), (msex_age['MAPE_Logit']*msex_age['W.Population']).sum(),(msex_age['MAPE_Logit']*msex_age['W.Population']).sum()/msex_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])


#Level 0:
    
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']=='All') & (icc_compare['Age']=='All')
#print('General:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'General')

#Level 1
##Sex
sex_dic = {1:'Female', 2:'Male'}
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']=='All') & (icc_compare['Age']=='All')
ind = [sex_dic[float(mape_compare.loc[i,'Sex'])] for i in mape_compare[mask].index]
#print('Sex:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Sex',ind)

##Race
race_dic = {1:'White', 2:'Black', 3:'Latino', 4:'Other'}
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']!='All') & (icc_compare['Age']=='All')
ind = [race_dic[float(mape_compare.loc[i,'Race'])] for i in mape_compare[mask].index]
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Race',ind)
##Age
age_dic = {3:'14yo', 4:'15yo', 5:'16yo', 6:'17yo', 7:'18+yo'}
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']=='All') & (icc_compare['Age']!='All')
ind = [age_dic[float(mape_compare.loc[i,'Age'])] for i in mape_compare[mask].index]
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Age',ind)

#Level 2
##Sex-Race
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']!='All') & (icc_compare['Age']=='All')
ind = [(sex_dic[float(mape_compare.loc[i,'Sex'])],race_dic[float(mape_compare.loc[i,'Race'])]) for i in mape_compare[mask].index]
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Sex/Race',ind)

##Sex-Age
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']=='All') & (icc_compare['Age']!='All')
ind = [(sex_dic[float(icc_compare.loc[i,'Sex'])],age_dic[float(icc_compare.loc[i,'Age'])]) for i in icc_compare[mask].index]
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Sex/Age',ind)

##Race-Age
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']!='All') & (icc_compare['Age']!='All')
ind = [(race_dic[float(icc_compare.loc[i,'Race'])],age_dic[float(icc_compare.loc[i,'Age'])]) for i in icc_compare[mask].index]
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Race/Age',ind)

#Level 3
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']!='All') & (icc_compare['Age']!='All')
ind = [(sex_dic[float(icc_compare.loc[i,'Sex'])],race_dic[float(icc_compare.loc[i,'Race'])],age_dic[float(icc_compare.loc[i,'Age'])]) for i in icc_compare[mask].index]
compiled = append_compiled(icc_compare, mape_compare, compiled, mask, 'Sex/Race/Age',ind)

compiled.to_csv(ROOT_DIR+r'Output/loss_table.csv')
#compiled.sort_values(['Scope','ICC'],ascending=False)
