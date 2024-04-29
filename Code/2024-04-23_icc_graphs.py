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


#r'''
st_total = pd.read_csv(ROOT_DIR+r'Output/st_total.csv',index_col=0)
mu = pd.read_csv(ROOT_DIR+r'Output/mu.csv',index_col=0)
std = pd.read_csv(ROOT_DIR+r'Output/std.csv',index_col=0)
ub = pd.read_csv(ROOT_DIR+r'Output/ub.csv',index_col=0)
lb = pd.read_csv(ROOT_DIR+r'Output/lb.csv',index_col=0)  
icc = pd.read_csv(ROOT_DIR+r'Output/icc_input_rf_general.csv',index_col=0)

sex_dic = {1:'Female', 2:'Male','All':'All'}
age_dic = {1:'12y', 2:'13y',3:'14y',4:'15y',5:'16y',6:'17y',7:'18y','All':'All'}
race_dic = {1:r'Indian/Alaska',2:r'Asian',3:r'Black',4:r'Hawaiian/PI',5:r'White',6:r'Latino',7:r'Multiple-Hispanic',8:'Multiple-Not Hispanic',9:'Missing',11:'Other','All':'All'}    

def all_icc_figures(dl: pd.DataFrame, icc: pd.DataFrame(), cols = ['sex','race4','age'], 
                    axis_limit = [0,.15], path: str = r'C:\Users\ba493\OneDrive - Yale University\Documents\GitHub\PPML403\Figures\ICC_Python/', y_lab:str = 'Estimated proportions'):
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
                
all_icc_figures(st_total,icc,['sex','race4','age'])
                