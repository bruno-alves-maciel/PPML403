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

logit = pd.read_csv(ROOT_DIR+r'Output/logit_benchmark_metrics.csv',index_col=0)
rf = pd.read_csv(ROOT_DIR+r'Output/rf_metrics.csv',index_col=0)

icc_compare = pd.concat([logit[['Sex','Race','Age','W.Population','Population','ICC']],rf['ICC']],axis=1)
icc_compare.columns = list(icc_compare.columns[:-2])+['ICC_Logit','ICC_RF']
mape_compare = pd.concat([logit[['Sex','Race','Age','W.Population','Population','MAPE']],rf['MAPE']],axis=1)
mape_compare.columns = list(mape_compare.columns[:-2])+['MAPE_Logit','MAPE_RF']

compiled = pd.DataFrame(columns=['Scope','Model', 'ICC','T.MAPE','M.MAPE'])


#Level 0:
    
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']=='All') & (icc_compare['Age']=='All')
print('General:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
gen = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
gen.index = ['General']


mgen = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
mgen.index = ['General']

com = pd.DataFrame([['General','G.Logit',gen['ICC_Logit'].values[0], mgen['MAPE_Logit'].values[0]*mgen['W.Population'].values[0],(mgen['MAPE_Logit']*mgen['W.Population']).sum()/mgen['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['General','G.RF',gen['ICC_RF'].values[0], mgen['MAPE_RF'].values[0]*mgen['W.Population'].values[0],(mgen['MAPE_RF']*mgen['W.Population']).sum()/mgen['W.Population'].sum()]],columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

#Level 1
##Sex
sex_dic = {1:'Female', 2:'Male'}
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']=='All') & (icc_compare['Age']=='All')
print('Sex:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
sex = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
sex.index = [sex_dic[float(i)] for i in icc_compare.loc[mask,'Sex']]
msex = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
msex.index = [sex_dic[float(i)] for i in mape_compare.loc[mask,'Sex']]

com = pd.DataFrame([['Sex','G.Logit',(sex['ICC_Logit']*sex['W.Population']).sum()/sex['W.Population'].sum(), (msex['MAPE_Logit']*msex['W.Population']).sum(),(msex['MAPE_Logit']*msex['W.Population']).sum()/msex['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Sex','G.RF',(sex['ICC_RF']*sex['W.Population']).sum()/sex['W.Population'].sum(), (msex['MAPE_RF']*msex['W.Population']).sum(),(msex['MAPE_RF']*msex['W.Population']).sum()/msex['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

##Race
race_dic = {1:'White', 2:'Black', 3:'Latino', 4:'Other'}
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']!='All') & (icc_compare['Age']=='All')
print('Race:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
race = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
race.index = [race_dic[float(i)] for i in icc_compare.loc[mask,'Race']]
mrace = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
mrace.index = [race_dic[float(i)] for i in mape_compare.loc[mask,'Race']]

com = pd.DataFrame([['Race','G.Logit',(race['ICC_Logit']*race['W.Population']).sum()/race['W.Population'].sum(), (mrace['MAPE_Logit']*mrace['W.Population']).sum(),(mrace['MAPE_Logit']*mrace['W.Population']).sum()/mrace['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Race','G.RF',(race['ICC_RF']*race['W.Population']).sum()/race['W.Population'].sum(), (mrace['MAPE_RF']*mrace['W.Population']).sum(),(mrace['MAPE_RF']*mrace['W.Population']).sum()/mrace['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
##Age
age_dic = {3:'14yo', 4:'15yo', 5:'16yo', 6:'17yo', 7:'18+yo'}
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']=='All') & (icc_compare['Age']!='All')
print('Age:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
age = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
age.index = [age_dic[float(i)] for i in icc_compare.loc[mask,'Age']]
mage = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
mage.index = [age_dic[float(i)] for i in mape_compare.loc[mask,'Age']]

com = pd.DataFrame([['Age','G.Logit',(age['ICC_Logit']*age['W.Population']).sum()/age['W.Population'].sum(), (mage['MAPE_Logit']*mage['W.Population']).sum(),(mage['MAPE_Logit']*mage['W.Population']).sum()/mage['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Age','G.RF',(age['ICC_RF']*age['W.Population']).sum()/age['W.Population'].sum(), (mage['MAPE_RF']*mage['W.Population']).sum(),(mage['MAPE_RF']*mage['W.Population']).sum()/mage['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

#Level 2
##Sex-Race
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']!='All') & (icc_compare['Age']=='All')
print('Sex-Race:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
sex_race = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
sex_race.index = [(sex_dic[float(icc_compare.loc[i,'Sex'])],race_dic[float(icc_compare.loc[i,'Race'])]) for i in icc_compare[mask].index]
msex_race = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
msex_race.index = [(sex_dic[float(mape_compare.loc[i,'Sex'])],race_dic[float(mape_compare.loc[i,'Race'])]) for i in mape_compare[mask].index]

com = pd.DataFrame([['Sex/Race','G.Logit',(sex_race['ICC_Logit']*sex_race['W.Population']).sum()/sex_race['W.Population'].sum(), (msex_race['MAPE_Logit']*msex_race['W.Population']).sum(),(msex_race['MAPE_Logit']*msex_race['W.Population']).sum()/msex_race['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Sex/Race','G.RF',(sex_race['ICC_RF']*sex_race['W.Population']).sum()/sex_race['W.Population'].sum(), (msex_race['MAPE_RF']*msex_race['W.Population']).sum(),(msex_race['MAPE_RF']*msex_race['W.Population']).sum()/msex_race['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE','M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

##Sex-Age
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']=='All') & (icc_compare['Age']!='All')
print('Sex-Age:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
sex_age = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
sex_age.index = [(sex_dic[float(icc_compare.loc[i,'Sex'])],age_dic[float(icc_compare.loc[i,'Age'])]) for i in icc_compare[mask].index]
msex_age = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
msex_age.index = [(sex_dic[float(mape_compare.loc[i,'Sex'])],age_dic[float(mape_compare.loc[i,'Age'])]) for i in mape_compare[mask].index]

com = pd.DataFrame([['Sex/Age','G.Logit',(sex_age['ICC_Logit']*sex_age['W.Population']).sum()/sex_age['W.Population'].sum(), (msex_age['MAPE_Logit']*msex_age['W.Population']).sum(),(msex_age['MAPE_Logit']*msex_age['W.Population']).sum()/msex_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Sex/Age','G.RF',(sex_age['ICC_RF']*sex_age['W.Population']).sum()/sex_age['W.Population'].sum(), (msex_age['MAPE_RF']*msex_age['W.Population']).sum(),(msex_age['MAPE_RF']*msex_age['W.Population']).sum()/msex_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE','M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

##Race-Age
mask = (icc_compare['Sex']=='All') & (icc_compare['Race']!='All') & (icc_compare['Age']!='All')
print('Race-Age:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
race_age = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
race_age.index = [(race_dic[float(icc_compare.loc[i,'Race'])],age_dic[float(icc_compare.loc[i,'Age'])]) for i in icc_compare[mask].index]
mrace_age = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
mrace_age.index = [(race_dic[float(mape_compare.loc[i,'Race'])],age_dic[float(mape_compare.loc[i,'Age'])]) for i in mape_compare[mask].index]

com = pd.DataFrame([['Race/Age','G.Logit',(race_age['ICC_Logit']*race_age['W.Population']).sum()/race_age['W.Population'].sum(), (mrace_age['MAPE_Logit']*mrace_age['W.Population']).sum(),(mrace_age['MAPE_Logit']*mrace_age['W.Population']).sum()/mrace_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Race/Age','G.RF',(race_age['ICC_RF']*race_age['W.Population']).sum()/race_age['W.Population'].sum(), (mrace_age['MAPE_RF']*mrace_age['W.Population']).sum(),(mrace_age['MAPE_RF']*mrace_age['W.Population']).sum()/mrace_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE','M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

#Level 3
mask = (icc_compare['Sex']!='All') & (icc_compare['Race']!='All') & (icc_compare['Age']!='All')
print('Sex-Race-Age:', icc_compare.loc[mask,'ICC_Logit'].values,icc_compare.loc[mask,'ICC_RF'].values)
sex_race_age = pd.concat([icc_compare.loc[mask,['W.Population','Population','ICC_Logit']],icc_compare.loc[mask,'ICC_RF']],axis=1)
sex_race_age.index = [(sex_dic[float(icc_compare.loc[i,'Sex'])],race_dic[float(icc_compare.loc[i,'Race'])],age_dic[float(icc_compare.loc[i,'Age'])]) for i in icc_compare[mask].index]
msex_race_age = pd.concat([mape_compare.loc[mask,['W.Population','Population','MAPE_Logit']],mape_compare.loc[mask,'MAPE_RF']],axis=1)
msex_race_age.index = [(sex_dic[float(mape_compare.loc[i,'Sex'])],race_dic[float(mape_compare.loc[i,'Race'])],age_dic[float(mape_compare.loc[i,'Age'])]) for i in mape_compare[mask].index]

com = pd.DataFrame([['Sex/Race/Age','G.Logit',(sex_race_age['ICC_Logit']*sex_race_age['W.Population']).sum()/sex_race_age['W.Population'].sum(), (msex_race_age['MAPE_Logit']*msex_race_age['W.Population']).sum(),(msex_race_age['MAPE_Logit']*msex_race_age['W.Population']).sum()/msex_race_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE', 'M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)
com = pd.DataFrame([['Sex/Race/Age','G.RF',(sex_race_age['ICC_RF']*sex_race_age['W.Population']).sum()/sex_race_age['W.Population'].sum(), (msex_race_age['MAPE_RF']*msex_race_age['W.Population']).sum(),(msex_race_age['MAPE_RF']*msex_race_age['W.Population']).sum()/msex_race_age['W.Population'].sum()]], columns=['Scope','Model', 'ICC','T.MAPE','M.MAPE'])
compiled = pd.concat([compiled,com],axis=0).reset_index(drop=True)

#Agregate
print((sex['ICC_Logit'].values*sex['W.Population']).sum())
print((sex['ICC_RF'].values*sex['W.Population']).sum())