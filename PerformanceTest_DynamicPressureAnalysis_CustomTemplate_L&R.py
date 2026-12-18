# -*- coding: utf-8 -*-
"""
Created on Tue Jan 17 11:23:50 2023

@author: Kate.Harrison
last updated: Eric.Honert
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from tkinter import messagebox
from XSENSORFunctions import readXSENSORFile, delimitTrial, createTSmat, zeroInsoleForce, findGaitEvents, padsFromTS, exportPressureMaps

save_on = 0
data_check = 0

# Sport: picks the pressure map colour scales. Ski, Snowboard, Nordic and
# Cycling have their own; any other sport uses the footwear scales
sport = 'WorkWear'

# Read in files
# only read .csv files for this work
fPath = 'Z:\\Testing Segments\\WorkWear_Performance\\2025_Performance_HighCutPFSWorkwearI_TimberlandPro\\Xsensor\\cropped\\'
fileExt = r".csv"
entries = [fName for fName in os.listdir(fPath) if fName.endswith(fileExt) and '0_' not in fName]

### set plot font size ###
SMALL_SIZE = 14
MEDIUM_SIZE = 16
BIGGER_SIZE = 18

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title


badFileList = []
config = []
subject = []
ct = []
movement = []
oOrder = []
side = []

toePmidstance = []
heelAreaLate = []
heelPLate = []
maxmaxToes = []

latPmidstance = []
latAreamidstance = []
medPmidstance = []
medAreamidstance = []

latPropMid = []
medPropMid = []
dorsalVar = []
maxDorsal = []

for fName in entries:   
    subName = fName.split(sep = "_")[0]
    ConfigTmp = fName.split(sep="_")[1]
    moveTmp = fName.split(sep = "_")[2].split(sep = '.')[0].lower()
    orderTmp = fName.split(sep = "_")[3][0]
    
    # Make sure the files are named FirstLast_Config_Movement_Trial# - The "if" statement won't work if there isn't a trial number next to the movement
    # if ('skater' in moveTmp) or ('cmj' in moveTmp) or ('run' in moveTmp) or ('walk' in moveTmp): # Note: good stride exclusion might need to be updated for agility movements
    if ('dh' in moveTmp) or ('uh' in moveTmp) or ('walk' in moveTmp):    
        tmpDat = readXSENSORFile(fName,fPath)
        tmpDat = delimitTrial(tmpDat,fName,fPath)
        tmpDat = createTSmat(fName, fPath, tmpDat)
        
        # Estimate the frequency from the time stamps
        freq = 1/np.mean(np.diff(tmpDat.time))
        if freq < 50:
            print('Time off for: ' + fName)
            print('Previous freq est:' + str(freq))
            print('Defaulting to 50 Hz for contact event estimations')
            freq = 50
        
        # Remove strides that are below 0.3 and above 2 seconds    
        timemin = 0.3
        timemax = 2
        
        # Compute cyclic events
        if len(tmpDat.LplantarMat) != 0:
            tmpDat.LForce = zeroInsoleForce(tmpDat.LForce,freq)
            [LHS,LTO] = findGaitEvents(tmpDat.LForce,freq)
            
            LGS = [] # GS indicates good step
            for jj in range(len(LHS)-1):
                if (LHS[jj+1] - LHS[jj]) > timemin*freq and LHS[jj+1] - LHS[jj] < timemax*freq:
                    LGS.append(jj)
                    
        if len(tmpDat.RplantarMat) != 0:
            tmpDat.RForce = zeroInsoleForce(tmpDat.RForce,freq)
            [RHS,RTO] = findGaitEvents(tmpDat.RForce,freq)
            
            RGS = [] # GS indicates good step
            for jj in range(len(RHS)-1):
                if (RHS[jj+1] - RHS[jj]) > timemin*freq and RHS[jj+1] - RHS[jj] < timemax*freq:
                    RGS.append(jj)

        answer = True # if data check is off. 
        if data_check == 1:
            # Presentation pressure maps of every pad: shared colour scales,
            # each pad averaged over its top 10% load frames
            pads = padsFromTS(tmpDat)
            mapName = tmpDat.subject +' '+ tmpDat.movement +' '+ tmpDat.config
            exportPressureMaps(pads, sport, 'dynamic', fPath + '2DPlots', mapName + '.png', mapName)
            if len(tmpDat.RplantarMat) != 0:
                plt.figure()
                plt.plot(tmpDat.RForce, label = 'Right Foot Total Force')
                for ii in range(len(RGS)):
                    plt.axvspan(RHS[RGS[ii]], RTO[RGS[ii]], color = 'lightgray', alpha = 0.5)
            elif len(tmpDat.LplantarMat) != 0:
                plt.figure()
                plt.plot(tmpDat.LForce, label = 'Left Foot Total Force')
                for ii in range(len(LHS)):
                    plt.axvspan(LHS[LGS[ii]], LTO[LGS[ii]], color = 'lightgray', alpha = 0.5)
            answer = messagebox.askyesno("Question","Is data clean?")

        plt.close('all')
        if answer == False:
            print('Adding file to bad file list')
            badFileList.append(fName)
    
        if answer == True:
            print('Estimating point estimates')
            if len(tmpDat.RplantarMat) != 0: 
                for ii in range(len(RGS)):
                    side.append('Right')
                    config.append(tmpDat.config)
                    subject.append(tmpDat.subject)
                    movement.append(moveTmp)
                    oOrder.append(orderTmp)
                    frames = RTO[RGS[ii]] - RHS[RGS[ii]]
                    ct.append(tmpDat.time[RTO[ii]]-tmpDat.time[RHS[ii]])
                    pct40 = RHS[RGS[ii]] + round(frames*.4)
                    pct50 = RHS[RGS[ii]] + round(frames*.5)
                    pct60 = RHS[RGS[ii]] + round(frames*.6)
                    pct90 = RHS[RGS[ii]] + round(frames*.9)
                    
                    maxmaxToes.append(np.max(tmpDat.RplantarToe[RHS[RGS[ii]]:RTO[RGS[ii]]])*6.895)
                    toePmidstance.append(np.mean(tmpDat.RplantarToe[pct40:pct60,:,:])*6.895)
                                       
                    heelAreaLate.append(np.count_nonzero(tmpDat.RplantarHeel[pct50:RTO[RGS[ii]], :, :])/(RTO[RGS[ii]] - pct50)/tmpDat.RplantarHeelSensNo*100) # making this from 50% stance time to toe off to match big data. Consider switing to 90% to toe off?
                    heelPLate.append(np.mean(tmpDat.RplantarHeel[pct90:RTO[RGS[ii]], :, :])*6.895)
    
                    latPmidstance.append(np.mean(tmpDat.RplantarLateral[pct40:pct60, :, :])*6.895)
                    latAreamidstance.append(np.count_nonzero(tmpDat.RplantarLateral[pct40:pct60, :, :])/(pct60-pct40)/tmpDat.RplantarLateralSensNo*100)
                    medPmidstance.append(np.mean(tmpDat.RplantarMedial[pct40:pct60, :, :])*6.895)
                    medAreamidstance.append(np.count_nonzero(tmpDat.RplantarMedial[pct40:pct60, :, :])/(pct60-pct40)/tmpDat.RplantarMedialSensNo*100)
                    latPropMid.append(np.sum(tmpDat.RplantarLateral[pct40:pct60, :, :])/np.sum(tmpDat.RplantarMat[pct40:pct60, :, :]))
                    medPropMid.append(np.sum(tmpDat.RplantarMedial[pct40:pct60, :, :])/np.sum(tmpDat.RplantarMat[pct40:pct60, :, :]))
                    
                    if len(tmpDat.dorsalMat) != 0: 
                        dorsalVar.append(np.std(tmpDat.dorsalMat[RHS[RGS[ii]]:RTO[RGS[ii]], :, :])/np.mean(tmpDat.dorsalMat[RHS[ii]:RTO[ii], :, :]))
                        maxDorsal.append(np.max(tmpDat.dorsalMat[RHS[RGS[ii]]:RTO[RGS[ii]], :, :])*6.895)
                        
                    else:
                        dorsalVar.append('nan')
                        maxDorsal.append('nan')
                        
            if len(tmpDat.LplantarMat) != 0:
                for ii in range(len(LGS)):
                    side.append('Left')
                    config.append(tmpDat.config)
                    subject.append(tmpDat.subject)
                    movement.append(moveTmp)
                    oOrder.append(orderTmp)
                    frames = LTO[LGS[ii]] - LHS[LGS[ii]]
                    ct.append(tmpDat.time(LTO[LGS[ii]])-tmpDat.time(LHS[LGS[ii]]))
                    pct40 = LHS[ii] + round(frames*.4)
                    pct50 = LHS[ii] + round(frames*.5)
                    pct60 = LHS[ii] + round(frames*.6)
                    pct90 = LHS[ii] + round(frames*.9)
                    
                    maxmaxToes.append(np.max(tmpDat.LplantarToe[LHS[LGS[ii]]:LTO[LGS[ii]]])*6.895)
                    toePmidstance.append(np.mean(tmpDat.LplantarToe[pct40:pct60,:,:])*6.895)
                                       
                    heelAreaLate.append(np.count_nonzero(tmpDat.LplantarHeel[pct50:LTO[LGS[ii]], :, :])/(LTO[LGS[ii]] - pct50)/tmpDat.LplantarHeelSensNo*100) # making this from 50% stance time to toe off to match big data. Consider switing to 90% to toe off?
                    heelPLate.append(np.mean(tmpDat.LplantarHeel[pct90:LTO[LGS[ii]], :, :])*6.895)
    
                    latPmidstance.append(np.mean(tmpDat.LplantarLateral[pct40:pct60, :, :])*6.895)
                    latAreamidstance.append(np.count_nonzero(tmpDat.LplantarLateral[pct40:pct60, :, :])/(pct60-pct40)/tmpDat.LplantarLateralSensNo*100)
                    medPmidstance.append(np.mean(tmpDat.LplantarMedial[pct40:pct60, :, :])*6.895)
                    medAreamidstance.append(np.count_nonzero(tmpDat.LplantarMedial[pct40:pct60, :, :])/(pct60-pct40)/tmpDat.LplantarMedialSensNo*100)
                    latPropMid.append(np.sum(tmpDat.LplantarLateral[pct40:pct60, :, :])/np.sum(tmpDat.LplantarMat[pct40:pct60, :, :]))
                    medPropMid.append(np.sum(tmpDat.LplantarMedial[pct40:pct60, :, :])/np.sum(tmpDat.LplantarMat[pct40:pct60, :, :]))
                    
                    if len(tmpDat.dorsalMat) != 0: 
                        dorsalVar.append(np.std(tmpDat.dorsalMat[LHS[LGS[ii]]:LTO[LGS[ii]], :, :])/np.mean(tmpDat.dorsalMat[LHS[ii]:tmpDat.LTO[ii], :, :]))
                        maxDorsal.append(np.max(tmpDat.dorsalMat[LHS[LGS[ii]]:LTO[LGS[ii]], :, :])*6.895)
                        
                    else:
                        dorsalVar.append('nan')
                        maxDorsal.append('nan')         
            
            
outcomes = pd.DataFrame({'Subject': list(subject), 'Movement':list(movement), 'Config':list(config), 'Order':list(oOrder), 'ContactTime':list(ct),
                         'toeP_mid':list(toePmidstance), 'maxmaxToes':list(maxmaxToes),
                         'heelPressure_late':list(heelPLate), 'heelAreaP':list(heelAreaLate),  
                         'latP_mid':list(latPmidstance), 'latArea_mid':list(latAreamidstance), 'latPropMid':list(latPropMid),
                         'medP_mid':list(medPmidstance), 'medArea_mid':list(medAreamidstance), 'medPropMid':list(medPropMid),
                         'dorsalVar':list(dorsalVar), 'maxDorsalP':list(maxDorsal)
                         
                         })

outfileName = fPath + '0_CompiledResults.csv'
if save_on == 1:
    if os.path.exists(outfileName) == False:
        outcomes.to_csv(outfileName, header=True, index = False)
    else:
        outcomes.to_csv(outfileName, mode='a', header=False, index = False) 
            
            
        


