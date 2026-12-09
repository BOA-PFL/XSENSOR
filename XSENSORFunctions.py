# -*- coding: utf-8 -*-
"""
Created on Tue May 13 11:31:04 2025

@author: Eric.Honert
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from dataclasses import dataclass
import scipy.signal as sig
from datetime import datetime

# list of functions 
def delimitTrial(inputDF,FName,FilePath):
    """
     This function uses ginput to delimit the start and end of a trial
    You will need to indicate on the plot when to start/end the trial. 
    You must use tkinter or plotting outside the console to use this function
    Parameters
    ----------
    inputDF : Pandas DataFrame
        DF containing all desired output variables.
    fName : str 
        File name
    FilePath : str
        Path of the desired file

    Returns
    -------
    outputDat: dataframe subset to the beginning and end of jumps.

    """

    # generic function to plot and start/end trial #
    if os.path.exists(FilePath+FName+'TrialSeg.npy'):
        trial_segment_old = np.load(FilePath+FName+'TrialSeg.npy', allow_pickle =True)
        trialStart = round(trial_segment_old[1][0,0])
        trialEnd = round(trial_segment_old[1][1,0])
        inputDF = inputDF.iloc[trialStart :trialEnd,:]
        outputDat = inputDF.reset_index(drop = True)
        
    else: 
        fig, ax = plt.subplots()
        insoleSide = inputDF['Insole'][0]
                   
        if (insoleSide == 'Left'): 
            # Left side
            totForce = inputDF['Est. Load (lbf)']*4.44822
        else:  
            
            totForce = inputDF['Est. Load (lbf).1']*4.44822
        print('Select a point on the plot to represent the beginning & end of trial')


        ax.plot(totForce, label = 'Total Force')
        fig.legend()
        pts = np.asarray(plt.ginput(2, timeout=-1))
        plt.close()
        outputDat = inputDF.iloc[int(np.floor(pts[0,0])) : int(np.floor(pts[1,0])),:]
        outputDat = outputDat.reset_index(drop = True)
        trial_segment = np.array([FName, pts], dtype = object)
        np.save(FilePath+FName+'TrialSeg.npy',trial_segment)

    return(outputDat)

def zeroInsoleForce(vForce,freq):
    """
    Function to detect "foot-off" pressure to zero the insole force during swing
    This is expecially handy when residual pressue on the foot "drops out" 
    during swing

    Parameters
    ----------
    vForce : list
        Vertical force (or approximate vertical force)
    freq : int
        Data collection frequency

    Returns
    -------
    newForce : list
        Updated vertical force
        

    """
    newForce = vForce
    # Quasi-constants
    zcoeff = 0.7
    
    windowSize = round(0.8*freq)
    
    zeroThresh = 50
    
    # Ensure that the minimum vertical force is zero
    vForce = vForce - np.min(vForce)
    
    # Filter the forces
    # Set up a 2nd order 10 Hz low pass buttworth filter
    cut = 10
    w = cut / (freq / 2) # Normalize the frequency
    b, a = sig.butter(2, w, 'low')
    # Filter the force signal
    vForce = sig.filtfilt(b, a, vForce)
        
    # Set the threshold to start to find possible gait events
    thresh = zcoeff*np.mean(vForce)
    
    # Allocate gait variables
    nearHS = []
    # Index through the force    
    for ii in range(len(vForce)-1):
        if vForce[ii] <= thresh and vForce[ii+1] > thresh: 
            nearHS.append(ii+1)
    
    nearHS = np.array(nearHS)
    nearHS = nearHS[(nearHS > windowSize)*(nearHS < len(vForce)-windowSize)]
    
    HS = []
    for idx in nearHS:
        HS_unity_slope = (vForce[idx-windowSize] - vForce[idx])/windowSize*np.array(range(windowSize))
        HS_sig = HS_unity_slope - vForce[idx-windowSize:idx]
        HS.append(idx-windowSize+np.argmax(HS_sig))
    
    newForce = newForce - np.median(newForce[HS])
    newForce[newForce < zeroThresh] = 0
    
    return(newForce)
    
def findGaitEvents(vForce,freq):
    """
    Function to determine foot contacts (here HS or heel strikes) and toe-off (TO)
    events using a gradient decent formula

    Parameters
    ----------
    vForce : list
        Vertical force (or approximate vertical force)
    freq : int
        Data collection frequency

    Returns
    -------
    HS : numpy array
        Heel strike (or foot contact) indicies
    TO : numpy array
        Toe-off indicies

    """
    # Quasi-constants
    zcoeff = 0.9
    
    # Set the threshold to start to find possible gait events
    thresh = zcoeff*np.mean(vForce)
    
    # Allocate gait variables
    nearHS = []
    nearTO = []
    # Index through the force 
    for ii in range(len(vForce)-1):
        if vForce[ii] <= thresh and vForce[ii+1] > thresh:
            nearHS.append(ii+1)
        if vForce[ii] > thresh and vForce[ii+1] <= thresh:
            nearTO.append(ii)
    
    nearHS = np.array(nearHS); nearTO = np.array(nearTO)
    # # Remove events that are too close to the start/end of the trial
    # nearHS = nearHS[(nearHS > windowSize)*(nearHS < len(vForce)-windowSize)]
    # nearTO = nearTO[(nearTO > windowSize)*(nearTO < len(vForce)-windowSize)]
    
    HS = []
    for idx in nearHS:
        #if idx < len(vForce)-windowSize:
            for ii in range(idx,0,-1):
                if vForce[ii] == 0 :
                    HS.append(ii)
                    break
    
    # Only utilize unique event detections
    HS = np.unique(HS)
    HS = np.array(HS)
    # Used to eliminate dections that could be due to the local minima in the 
    # middle of a walking step 
    HS = HS[vForce[HS]<100]
    
    # Only search for toe-offs that correspond to heel-strikes
    TO = []
    newHS = []
    for ii in range(len(HS)):
        tmp = np.where(nearTO > HS[ii])[0]
        if len(tmp) > 0:
            idx = nearTO[tmp[0]]
            #if idx < len(vForce)-windowSize:
            for jj in range(idx,len(vForce)):
                if vForce[jj] == 0 :
                    newHS.append(HS[ii])
                    TO.append(jj)
                    break
                # if (len(TO)-1) < ii:
                #     np.delete(HS,ii)
        else:
            np.delete(HS,ii)
    
    if newHS[-1] > TO[-1]:
        newHS = newHS[:-1]
            
    return(newHS,TO)

def readXSENSORFile(inputName,FilePath):
    """
    Open and provide a dataframe for an XSENSOR file

    Parameters
    ----------
    inputName : str
        File name (.csv)
    FilePath : str
        Destination where the file is stored

    Returns
    -------
    dat : pandas dataframe
        Dataframe of the XSENSOR data

    """
    dat = pd.read_csv(FilePath+inputName, sep=',', header = 0, low_memory=False)
    if dat.shape[1] == 2:
        dat = pd.read_csv(FilePath+inputName, sep=',', header = 1, low_memory=False)
    return(dat)

## setting up data classes for 6 possible combos: DorsalRightCOP, DorsalLeftCOP, RightLeftCOP, DorsalRightnoCOP, DorsalLeftnoCOP, RightLeftnoCOP
   
@dataclass    
class tsData:
    time: np.array
    
    dorsalMat: np.array
    dorsalForefoot: np.array
    dorsalMidfoot: np.array
    dorsalInstep: np.array 
    dorsalSensNo: int
    dorsalForefootSensNo: int
    dorsalMidfootSensNo: int
    dorsalInstepSensNo: int
    
    LplantarMat: np.array
    LplantarToe: np.array 
    LplantarForefoot: np.array 
    LplantarMidfoot: np.array 
    LplantarHeel: np.array 
    LplantarLateral: np.array
    LplantarMedial: np.array
    LplantarSensNo: int
    LplantarToeSensNo: int
    LplantarForefootSensNo: int
    LplantarMidfootSensNo: int
    LplantarHeelSensNo: int
    LplantarLateralSensNo: int
    LplantarMedialSensNo: int
    
    RplantarMat: np.array
    RplantarToe: np.array 
    RplantarForefoot: np.array 
    RplantarMidfoot: np.array 
    RplantarHeel: np.array 
    RplantarLateral: np.array
    RplantarMedial: np.array
    RplantarSensNo: int
    RplantarToeSensNo: int
    RplantarForefootSensNo: int
    RplantarMidfootSensNo: int
    RplantarHeelSensNo: int
    RplantarLateralSensNo: int
    RplantarMedialSensNo: int
 
    LForce: np.array    
    RForce: np.array
    
    LCOP_X: np.array 
    LCOP_Y: np.array 

    RCOP_X: np.array 
    RCOP_Y: np.array 
    
    Lacc: np.array
    Lgyr: np.array
    
    Racc: np.array
    Rgyr: np.array

    config: str
    movement: str
    subject: str
    
    fullDat: pd.DataFrame #entire stored dataframe. 

def createTSmat(inputName,FilePath,dat):
    """ 
    Reads in file, creates 3D time series matrix (foot length, foot width, time) to be plotted and features
    are extracted. The result is a dataclass which can be used for further plotting. Requires findGaitEvents function.
    """       
    subj = inputName.split(sep="_")[0]
    config = inputName.split(sep="_")[1]
    movement = inputName.split(sep = '_')[2] 
    
    time = np.array([((datetime.strptime(timestr,' %H:%M:%S.%f')-datetime(1900,1,1)).total_seconds()) for timestr in dat.Time])
    time = time - time[0]
    
    RplantarMat = []
    RplantarToe = []
    RplantarForefoot = []
    RplantarMidfoot = []
    RplantarHeel = []
    RplantarLateral = []
    RplantarMedial = []
    RplantarSensNo = []
    RplantarToeSensNo = []
    RplantarForefootSensNo = []
    RplantarMidfootSensNo = []
    RplantarHeelSensNo = []
    RplantarLateralSensNo = []
    RplantarMedialSensNo = []
    RForce = []
    RCOP_Y = []
    RCOP_X = []
    Racc = []
    Rgyr = []

    LplantarMat = []
    LplantarToe = []
    LplantarForefoot = []
    LplantarMidfoot = []
    LplantarHeel = []
    LplantarLateral = []
    LplantarMedial = []
    LplantarSensNo = []
    LplantarToeSensNo = []
    LplantarForefootSensNo = []
    LplantarMidfootSensNo = []
    LplantarHeelSensNo = []
    LplantarLateralSensNo = []
    LplantarMedialSensNo = []
    LForce = []
    LCOP_Y = []
    LCOP_X = []
    Lacc = []
    Lgyr = []
    
    dorsalMat = []
    dorsalForefoot = []
    dorsalMidfoot = []
    dorsalInstep = []
    dorsalSensNo =[]
    dorsalForefootSensNo = []
    dorsalMidfootSensNo = []
    dorsalInstepSensNo = []

    if 'Insole' in dat.columns:
        if  dat['Insole'][0] == 'Left':      # check to see if right insole used
           
            LplantarSensel = dat.loc[:,'S_1_5':'S_31_5']
            
            headers = LplantarSensel.columns
            store_r = []
            store_c = []
           
            for name in headers:
                store_r.append(int(name.split(sep = "_")[1])-1)
                store_c.append(int(name.split(sep = "_")[2].split(sep=".")[0])-1)
            
            LplantarMat = np.zeros((dat.shape[0], np.max(store_r)+1,np.max(store_c)+1))
            
            for ii in range(len(headers)):
                LplantarMat[:, store_r[ii],store_c[ii]] = LplantarSensel.iloc[:,ii]
            
            LplantarMat[LplantarMat < 1] = 0
            LplantarToe = LplantarMat[:,:7,:]
            LplantarForefoot = LplantarMat[:,7:15, :]
            LplantarMidfoot = LplantarMat[:,15:25,:]
            LplantarHeel = LplantarMat[:,25:, :]
            # Lateral is the high columns and medial the low ones, the same
            # sense as the right foot below. These previously read [:,:,:4:]
            # and [:,:,:4] - the same columns twice - so left lateral and
            # left medial came back as the identical array. The SensNo counts
            # underneath were already on this convention and are unchanged.
            LplantarLateral = LplantarMat[:,:,4:]
            LplantarMedial = LplantarMat[:,:,:4]
            # Sensel Number Computation: note this needs to match the column/row
            # callouts from the lines above
            store_r = np.array(store_r); store_c = np.array(store_c)
            LplantarSensNo = len(store_r)
            LplantarToeSensNo = len(np.where(store_r < 7)[0])
            LplantarForefootSensNo = len(np.where((store_r >= 7)*(store_r < 15))[0])
            LplantarMidfootSensNo = len(np.where((store_r >= 15)*(store_r < 25))[0])
            LplantarHeelSensNo = len(np.where(store_r >= 25)[0])
            LplantarLateralSensNo = len(np.where(store_c >= 4)[0])
            LplantarMedialSensNo = len(np.where(store_c < 4)[0])
            
            LForce = dat['Est. Load (lbf)']*4.44822
        
        if dat['Insole'][0] != 'Right' and dat['Insole'][0] != 'Left' :       # check to see if dorsal pad was used
            dorsalSensel = dat.loc[:,'S_1_1':'S_18_10']
            
        elif 'Insole.1' in dat.columns:
            if dat['Insole.1'][0] != 'Right' and dat['Insole.1'][0] != 'Left' :
                dorsalSensel = dat.loc[:,'S_1_1':'S_18_10']
                
        if 'dorsalSensel' in locals():
            headers = dorsalSensel.columns
            store_r = []
            store_c = []

            for name in headers:
                store_r.append(int(name.split(sep = "_")[1])-1)
                store_c.append(int(name.split(sep = "_")[2].split(sep=".")[0])-1)
            
            dorsalMat = np.zeros((dat.shape[0], np.max(store_r)+1,np.max(store_c)+1))
            
            for ii in range(len(headers)):
                dorsalMat[:, store_r[ii],store_c[ii]] = dorsalSensel.iloc[:,ii]
            
            
            dorsalMat = np.flip(dorsalMat, axis = 0) 
            dorsalMat[dorsalMat < 0.1] = 0  # 0.1 used here due to the lower calibration range of the dorsal sensor pad
            
            dorsalForefoot = dorsalMat[:,:6,:]
            dorsalMidfoot = dorsalMat[:,6:12, :]
            dorsalInstep = dorsalMat[:,12:, :]
            # Sensel Number Computation: note this needs to match the column/row
            # callouts from the lines above
            store_r = np.array(store_r)
            dorsalSensNo = len(store_r)
            dorsalForefootSensNo = len(np.where(store_r < 6)[0])
            dorsalMidfootSensNo = len(np.where((store_r >= 6)*(store_r < 12))[0])
            dorsalInstepSensNo = len(np.where(store_r >= 12)[0])
            
        
        if  dat['Insole'][0] == 'Right':  # check to see if left insole used
            RplantarSensel = dat.loc[:, 'S_1_2':'S_31_7'] 
            RForce = dat['Est. Load (lbf)']*4.44822
        
        elif  'Insole.1' in dat.columns:
            if dat['Insole.1'][0] == 'Right':
                if 'dorsalSensel' in locals():
                    RplantarSensel = dat.loc[:, 'S_1_2.1':'S_31_7']
                    RForce = dat['Est. Load (lbf).1']*4.44822

                else:
                    # Which block the right plantar lives in depends on how many
                    # sensel blocks the export carries, not on Insole.1 naming
                    # the foot. A trial with a right insole and no dorsal pad
                    # still has Insole and Insole.1 columns, but only ONE sensel
                    # block, and that block is unsuffixed. Pick on what is
                    # actually there rather than assuming the newer export.
                    if 'S_1_2.1' in dat.columns and 'S_31_7.1' in dat.columns:
                        RplantarSensel = dat.loc[:, 'S_1_2.1':'S_31_7.1']
                    else:
                        RplantarSensel = dat.loc[:, 'S_1_2':'S_31_7']
                    RForce = dat['Est. Load (lbf).1']*4.44822
            
        if 'RplantarSensel' in locals():  
            headers = RplantarSensel.columns
            store_r = []
            store_c = []
              
            for name in headers:
               store_r.append(int(name.split(sep = "_")[1])-1)
               store_c.append(int(name.split(sep = "_")[2].split(sep=".")[0])-1)
           
            RplantarMat = np.zeros((dat.shape[0], np.max(store_r)+1,np.max(store_c)+1))
           
            for ii in range(len(headers)):
               RplantarMat[:, store_r[ii],store_c[ii]] = RplantarSensel.iloc[:,ii]
            
            RplantarMat[RplantarMat < 1] = 0
            RplantarToe = RplantarMat[:,:7,:]
            RplantarForefoot = RplantarMat[:,7:15, :]
            RplantarMidfoot = RplantarMat[:,15:25,:]
            RplantarHeel = RplantarMat[:,25:, :]
            RplantarLateral = RplantarMat[:,:,4:]
            RplantarMedial = RplantarMat[:,:,:4]
            # Sensel Number Computation: note this needs to match the column/row
            # callouts from the lines above
            store_r = np.array(store_r); store_c = np.array(store_c)
            RplantarSensNo = len(store_r)
            RplantarToeSensNo = len(np.where(store_r < 7)[0])
            RplantarForefootSensNo = len(np.where((store_r >= 7)*(store_r < 15))[0])
            RplantarMidfootSensNo = len(np.where((store_r >= 15)*(store_r < 25))[0])
            RplantarHeelSensNo = len(np.where(store_r >= 25)[0])
            RplantarLateralSensNo = len(np.where(store_c >= 4)[0])
            RplantarMedialSensNo = len(np.where(store_c < 4)[0])
          
            # RForce = dat['Est. Load (lbf).1']*4.44822
                
        # Store COP metrics
        if 'COP Row' in dat.columns:  
            if dat['Insole'][0] == 'Left':
                LCOP_Y = dat['COP Column']
                LCOP_X = dat['COP Row']
                
            if dat['Insole'][0] == 'Right':
                RCOP_Y = dat['COP Column']
                RCOP_X = dat['COP Row']
               
            if 'Insole.1' in dat.columns:
                if dat['Insole.1'][0] == 'Right':
                    RCOP_Y = dat['COP Column.1']
                    RCOP_X = dat['COP Row.1']
        
        # Store IMU metrics 
        if 'IMU AX' in dat.columns:  
            if dat['Insole'][0] == 'Left':
                Lacc = np.array([dat['IMU AX'], dat['IMU AY'], dat['IMU AZ']]).T
                Lgyr = np.array([dat['IMU GX'], dat['IMU GY'], dat['IMU GZ']]).T
                
            if dat['Insole'][0] == 'Right':
                Racc = np.array([dat['IMU AX'], dat['IMU AY'], dat['IMU AZ']]).T
                Rgyr = np.array([dat['IMU GX'], dat['IMU GY'], dat['IMU GZ']]).T
               
            if 'Insole.1' in dat.columns:
                if dat['Insole.1'][0] == 'Right':
                    Racc = np.array([dat['IMU AX.1'], dat['IMU AY.1'], dat['IMU AZ.1']]).T
                    Rgyr = np.array([dat['IMU GX.1'], dat['IMU GY.1'], dat['IMU GZ.1']]).T
        
                
    result = tsData(time,dorsalMat, dorsalForefoot, dorsalMidfoot, dorsalInstep, 
                     dorsalSensNo, dorsalForefootSensNo, dorsalMidfootSensNo, dorsalInstepSensNo,
                     LplantarMat, LplantarToe, LplantarForefoot, LplantarMidfoot, LplantarHeel, LplantarLateral, LplantarMedial,
                     LplantarSensNo, LplantarToeSensNo, LplantarForefootSensNo, LplantarMidfootSensNo, LplantarHeelSensNo, LplantarLateralSensNo, LplantarMedialSensNo,
                     RplantarMat, RplantarToe, RplantarForefoot, RplantarMidfoot, RplantarHeel,  RplantarLateral, RplantarMedial,
                     RplantarSensNo, RplantarToeSensNo, RplantarForefootSensNo, RplantarMidfootSensNo, RplantarHeelSensNo, RplantarLateralSensNo, RplantarMedialSensNo,
                     LForce, RForce,
                     LCOP_X, LCOP_Y, RCOP_X, RCOP_Y,
                     Lacc,Lgyr,Racc,Rgyr,
                     config, movement, subj, dat)
    
    return(result)


#______________________________________________________________________________
# Turn detection. Used by the snowboard script to make toe-edge and heel-edge
# peaks alternate; the ski script carried a byte-identical copy that nothing
# in it ever called.


def EnsureTurnsAlternate(turndet1,turndet2,peaks1,peaks2):
    """
    This function takes 2 signals that alternate (such as left and right) with
    events that have been detected within those signals. It makes sure that the
    detected events (or peaks) oscillates between the two signals. If there are
    multiple events detected between events from the other signal, the event
    with the highest peak will be kept and the others eliminated.

    Parameters
    ----------
    turndet1 : numpy array
        Signal associated with the detected peaks from peaks1
    turndet2 : numpy array
        Signal associated with the detected peaks from peaks2
    peaks1 : numpy array
        Peaks detected from the function "find_peaks" (scipy library) from turndet1
    peaks2 : numpy array
        Peaks detected from the function "find_peaks" (scipy library) from turndet2

    Returns
    -------
    peaks1 : numpy array
        Cleaned peaks1 that oscillates with peaks2
    peaks2 : numpy array
        Cleaned peaks1 that oscillates with peaks1

    """
    # If the are multiple detected peaks after the last turn detection
    if peaks1[-2] > peaks2[-1]:
        idx_multiple = np.where(peaks1>peaks2[-1])[0]
        idx = np.argmax(turndet1[peaks1[idx_multiple]])
        # Remove the other detected peaks
        idx_remove = np.delete(idx_multiple,idx)
        peaks1 = np.delete(peaks1,idx_remove)
    
    if peaks2[-2] > peaks1[-1]:
        idx_multiple = np.where(peaks2>peaks1[-1])[0]
        idx = np.argmax(turndet2[peaks2[idx_multiple]])
        # Remove the other detected peaks
        idx_remove = np.delete(idx_multiple,idx)
        peaks2 = np.delete(peaks2,idx_remove)
    
    # Ensure that the entire signal oscillates between peaks1 and peaks2
    jj = 0
    it = 0
    while jj <= len(peaks2)-2 and it < 1000:
        it = it + 1
        if peaks1[jj] < peaks2[jj] and peaks1[jj+1] > peaks2 [jj] and peaks1[jj+1] < peaks2 [jj+1]:
            # A normal turn
            jj = jj+1
        else:
            if peaks2[jj+1] < peaks1[jj+1]:
                # Multiple detected peaks from the following signal before a peak from the leading signal
                idx_multiple = np.where((peaks2>peaks1[jj])*(peaks2<peaks1[jj+1])==True)[0]
                # Figure out which of multiple peaks is higher
                idx = np.argmax(turndet2[peaks2[idx_multiple]])
                # Remove the other detected peaks
                idx_remove = np.delete(idx_multiple,idx)
                peaks2 = np.delete(peaks2,idx_remove)
            else:
                # Multiple detected peaks from the leading signal before a peak from the following signal
                if jj == 0:
                    idx_multiple = np.where(peaks1<peaks2[jj])[0]  
                else:
                    idx_multiple = np.where((peaks1>peaks2[jj-1])*(peaks1<peaks2[jj])==True)[0]    
                idx = np.argmax(turndet1[peaks1[idx_multiple]])
                # Remove the other detected peaks
                idx_remove = np.delete(idx_multiple,idx)
                peaks1 = np.delete(peaks1,idx_remove)
        
    return(peaks1,peaks2)

#______________________________________________________________________________
# Processing-decision helpers.
# Note: these three functions are kept byte-identical to the copies in the
# other BOA-PFL repos:
#     TreadmillCodeBOA/Python/TreadmillFunctions.py
#     OvergroundLabCode/Python/OvergroundFunctions.py
#     IMU_BOA/IMUFunctions.py
# There is no shared package across these repos, so if you change one,
# change the others in the same commit. Verified identical 2026-12-09:
# loadProcessingDecisions 2544 chars, saveProcessingDecision 1831,
# askDataCheck 2581.


def loadProcessingDecisions(fPath, scriptName):
    """
    Load the data-quality decisions recorded by previous runs of this script.

    Decisions live in 0_ProcessingDecisions_<scriptName>.csv beside the data.
    The name carries the script because one data folder is often read by
    several scripts, and they do not judge the same thing - a trial that is
    unusable for one analysis can be perfectly good for another. A shared file
    would let one script's rejection silently govern the rest.

    The file is append-only: correcting a decision means adding a later row for
    the same file rather than editing the original, so the record of what was
    judged and when is preserved. The most recent row for a file is the one
    that counts.

    Reading these back is what stops a trial being judged a second time. A file
    already marked good is processed without the dialog box appearing again.

    Rejected files are left where they are. Nothing is moved out of the folder,
    so a rejected trial can still be opened and looked at; it is this record,
    not the folder, that decides what gets processed.

    Parameters
    ----------
    fPath : str
        Path to the folder holding the data and the decision file
    scriptName : str
        Short name of the calling script, set as a constant at the top of it

    Returns
    -------
    decisions : dict
        File name -> 'good' or 'bad'. Empty if nothing has been decided yet.

    """
    decisionFile = fPath + '0_ProcessingDecisions_' + scriptName + '.csv'
    if os.path.exists(decisionFile) == False:
        return {}

    dat = pd.read_csv(decisionFile)

    # The latest row for a file wins. Sort on the parsed timestamp, not on the
    # raw text: opening this file in Excel to correct a decision rewrites every
    # timestamp into the local format, and sorting those as text puts 9:52
    # after 10:15 because the hour has no leading zero. A row whose timestamp
    # will not parse at all is taken as the newest, since that is almost always
    # someone having typed a correction in by hand.
    stamps = pd.to_datetime(dat['Timestamp'], errors='coerce', format='mixed')
    dat['SortStamp'] = stamps
    dat_sorted = dat.sort_values('SortStamp', kind='stable', na_position='last')
    latest = dat_sorted.drop_duplicates(subset='FileName', keep='last')

    # Preallocate
    decisions = {}
    for ii in range(len(latest)):
        fName = latest['FileName'].iloc[ii]
        decisions[fName] = latest['Decision'].iloc[ii]

    return decisions

def saveProcessingDecision(fPath, scriptName, fName, decision, Subject='', Config='', reason=''):
    """
    Append one data-quality decision to this script's decision file.

    Call this inside the processing loop, immediately after the decision is
    made, so that a run which fails part way through still keeps every decision
    taken up to that point.

    Note: this appends on purpose, and is the one place in these scripts where
    appending is correct. The file is a decision history that must never be
    overwritten. Data outputs are a different matter - those are written fresh
    each run, because appending to them produces duplicate rows.

    Parameters
    ----------
    fPath : str
        Path to the folder holding the data
    scriptName : str
        Short name of the calling script, matching loadProcessingDecisions
    fName : str
        Name of the file the decision applies to. For IMU trials this is the
        low-g file, since that is what the processing loops index through.
    decision : str
        'good' or 'bad'
    Subject : str
        Subject name, for reading the file by eye
    Config : str
        Configuration, for reading the file by eye
    reason : str
        Free text. Worth filling in when a trial is rejected.

    Returns
    -------
    None

    """
    decisionFile = fPath + '0_ProcessingDecisions_' + scriptName + '.csv'
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    row = pd.DataFrame({'Timestamp':[stamp], 'FileName':[fName],
                        'Subject':[Subject], 'Config':[Config],
                        'Decision':[decision], 'Reason':[reason]})

    # Only write the header when the file is being created
    writeHeader = os.path.exists(decisionFile) == False
    row.to_csv(decisionFile, mode='a', header=writeHeader, index=False)


def askDataCheck(question='Is data clean?', title='Data check'):
    """
    Ask whether a trial's data is clean, telling a real answer apart from an
    interrupted one.

    messagebox.askyesno cannot do this. It returns False both when the
    reviewer presses No and when the dialog is destroyed without being
    answered - restarting the kernel part way through a data check, for
    instance - so an interruption was recorded as a rejection and the trial
    stayed excluded on every later run. askyesnocancel is no help: it returns
    False on destroy as well, not None (measured 2026-12-09).

    So the dialog is built here rather than taken from messagebox. The result
    is set only inside a button callback, which means anything else that ends
    the dialog - the window's X, a kernel restart, the process dying - leaves
    it unset, and the caller is told that nothing was decided.

    Parameters
    ----------
    question : str
        The question to put to the reviewer.
        Ex: 'Is data clean?'
    title : str
        Title for the dialog window.
        Ex: 'Data check'

    Returns
    -------
    answer : bool or None
        True if the reviewer accepted the trial, False if they rejected it,
        None if the question was never answered. NEVER record a decision when
        it is None. Tests of the form `answer == True` and `answer == False`
        are both False for None, so an unanswered trial falls through to the
        next run untouched.

    """
    # Imported here rather than at the top of the module: these function
    # files are imported by scripts that may run without a display, and a
    # missing tk should not stop them loading.
    import tkinter as tk

    # The answer lives in a container rather than a plain name so the button
    # callbacks can set it. Its ABSENCE is the signal that nothing was
    # decided, which is why nothing pre-seeds it with a default
    holder = {}

    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)
    root.attributes('-topmost', True)

    def pressedYes():
        """Yes: the reviewer accepts the trial."""
        holder['answer'] = True
        root.quit()

    def pressedNo():
        """No: the reviewer rejects the trial."""
        holder['answer'] = False
        root.quit()

    # Closing the window is deliberately NOT an answer. This handler leaves
    # holder alone, so the caller gets None and records nothing
    root.protocol('WM_DELETE_WINDOW', root.quit)

    prompt = tk.Label(root, text=question, padx=30, pady=20)
    prompt.pack()

    buttonRow = tk.Frame(root)
    buttonRow.pack(pady=(0, 15))

    yesButton = tk.Button(buttonRow, text='Yes', width=10, command=pressedYes)
    yesButton.pack(side='left', padx=10)

    noButton = tk.Button(buttonRow, text='No', width=10, command=pressedNo)
    noButton.pack(side='left', padx=10)

    root.lift()
    root.mainloop()

    # mainloop has returned, either from a button or because the window went
    # away. quit only leaves the loop, so the window is destroyed here. It may
    # already be gone, which is not an error worth stopping the run for
    try:
        root.destroy()
    except Exception:
        pass

    answer = holder.get('answer', None)

    if answer is None:
        print('Data check was not answered - no decision recorded')

    return answer
