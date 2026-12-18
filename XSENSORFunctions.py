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
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import Ellipse
from matplotlib.transforms import ScaledTranslation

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
            LplantarLateral = LplantarMat[:,:,:4:]
            LplantarMedial =LplantarMat[:,:,:4]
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
                    # RplantarSensel = dat.loc[:, 'S_1_2':'S_31_7'] # original xsensor export columns
                    RplantarSensel = dat.loc[:, 'S_1_2.1':'S_31_7.1'] # updated xsensor export columns as of Jan 26?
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


# ______________________________________________________________________________
# Presentation pressure maps: shared three-zone colour scales [kPa]
# Three zones: insufficient (light grey -> grey), optimal (light green ->
# green), excessive (amber -> dark red); palest grey below the sensor floor,
# deepest red above the scale, blank where there is no sensor. Each zone
# takes a third of the colour bar whatever its width in kPa. The same scale
# must be used for every map that is compared (scaleFor), never the file's
# own maximum.
# From the Dec 2026 survey of Z:\Testing Segments (PressureRangeSurvey, 1,970
# sampled trials; see README.md).
#   floor = pad noise floor (plantar 1 psi, dorsal 0.1 psi)
#   low   = 25th percentile of loaded sensels  (below = insufficient)
#   high  = 90th percentile                    (above = excessive)
#   vmax  = 99th percentile                    (top of the colour bar)
# Static = time-averaged map, dynamic = single frames.
PRESSURE_RANGES = {
    ('dorsal', 'static', 'Footwear + cycling'):   dict(floor=0.69, low=6, high=25, vmax=50),
    ('dorsal', 'dynamic', 'Footwear + cycling'):  dict(floor=0.69, low=6, high=25, vmax=70),
    ('dorsal', 'static', 'Ski boots'):            dict(floor=0.69, low=20, high=55, vmax=130),
    ('dorsal', 'dynamic', 'Ski boots'):           dict(floor=0.69, low=13, high=55, vmax=160),
    ('dorsal', 'static', 'Snowboard boots'):      dict(floor=0.69, low=7, high=45, vmax=120),
    ('dorsal', 'dynamic', 'Snowboard boots'):     dict(floor=0.69, low=7, high=55, vmax=110),
    ('plantar', 'static', 'Footwear + snow'):     dict(floor=6.895, low=13, high=60, vmax=110),
    ('plantar', 'static', 'Cycling'):             dict(floor=6.895, low=10, high=30, vmax=50),
    ('plantar', 'dynamic', 'Ground contact'):     dict(floor=6.895, low=16, high=100, vmax=250),
    ('plantar', 'dynamic', 'Snow'):               dict(floor=6.895, low=17, high=75, vmax=150),
    ('plantar', 'dynamic', 'Cycling'):            dict(floor=6.895, low=13, high=45, vmax=100),
    ('cuff', 'static', 'Ski cuff'):               dict(floor=6.895, low=11, high=35, vmax=75),
    ('cuff', 'dynamic', 'Ski cuff'):              dict(floor=6.895, low=17, high=65, vmax=140),
}

# Snow sports share a dynamic plantar scale: boots spread the load, so
# plantar peaks sit well below running and court sports
SNOW_SPORTS = ['Ski', 'Snowboard', 'Nordic']

# ______________________________________________________________________________
# Colours and drawing options
ZONE_COLOURS = {
    'insufficient': ['#dadada', '#bcbcbc'],   # light greys; kept narrow so smoothed maps don't show dark rings
    'optimal':      ['#d3eecf', '#2e9b45'],
    'excessive':    ['#f6c445', '#8e1b1b'],
}
BELOW_FLOOR = '#ececec'
OVER = '#6a1010'
NO_SENSOR = (1, 1, 1, 0)    # transparent
OUTLINE_GREY = '#9a9a9a'    # body outlines (foot, leg)
LABEL_GREY = '#6b6b6b'      # body labels (toes, heel, knee ...)
BODY_FILL = '#f3f3f3'       # inside of the body outlines

SIGMA_DEFAULT = 1.0         # blur on smoothed maps [sensels]; 0 = no blur
BLEND_DEFAULT = 0.08        # soft zone borders on smoothed maps (+/-24% of a zone)
OUTLINE_ROW_SIGMA = 2.0     # smoothing of the insole edge along its length [sensel rows]
OUTLINE_CORNER = 1.0        # rounding of toe / heel corners [sensels]

# ______________________________________________________________________________
# Body outlines
# XSENSOR 31 x 9 insole layout (first, last sensor column per row, toe row
# first). Left and right insoles are exported with the same layout, so
# plantar maps of both feet share this outline; the dorsal foot uses it too.
INSOLE_ROWS = [(1, 4), (1, 5), (0, 6), (0, 6), (0, 7), (0, 7), (0, 7), (0, 8), (0, 8), (0, 8), (0, 8),
               (1, 8), (1, 8), (1, 8)] + [(2, 8)] * 15 + [(3, 7), (4, 6)]

# Dorsal pad region on that foot, in insole sensel units (rows from the toe
# tip, columns across): toe end at y0, ankle end at y1, widths w0 / w1 and
# centre line x0 / x1 at each end. The toe end is bowed by toeCurve so the
# pad reads as wrapping over the instep.
DORSAL_REGION = dict(y0=7.2, y1=22.8, w0=7.4, w1=5.0, x0=4.4, x1=5.0, toeCurve=1.0)

# Leg seen from above where it meets the foot (centre x, y, width, height)
LEG = (5.0, 23.8, 4.6, 3.6)

# Right edge of a lower leg seen from the front, as (y down, x across) in
# insole sensel units around the 31 x 9 cuff pad (columns 0..8, rows 0..30).
# The left edge is mirrored about the pad's centre line. Knee at the top,
# ankle at the bottom.
LEG_EDGE = [(-6.5, 10.2), (-3.0, 10.9), (1.0, 11.6), (6.0, 11.5), (12.0, 10.7), (18.0, 9.7),
            (24.0, 8.9), (29.0, 8.4), (33.0, 8.9), (37.0, 9.6)]


def scaleGroup(pad, movement, sport):
    """
    Name of the scale group a sport uses for a pad and movement type. Sports
    were grouped where their pressure distributions overlapped in the survey.

    Parameters
    ----------
    pad : str
        'dorsal', 'plantar' or 'cuff'
    movement : str
        'static' or 'dynamic'
    sport : str
        sport folder under Z:\\Testing Segments, e.g. 'Ski', 'Court'

    Returns
    -------
    group : str
        scale group, a key part of PRESSURE_RANGES

    """
    if pad == 'cuff':
        return 'Ski cuff'
    if pad == 'dorsal':
        if sport == 'Ski':
            return 'Ski boots'
        if sport == 'Snowboard':
            return 'Snowboard boots'
        # Note: Nordic has no dorsal data yet, so it falls in the footwear group
        return 'Footwear + cycling'
    if sport == 'Cycling':
        return 'Cycling'
    if movement == 'static':
        return 'Footwear + snow'
    if sport in SNOW_SPORTS:
        return 'Snow'
    return 'Ground contact'


def scaleFor(pad, movement, sport):
    """
    Cut-offs of the shared colour scale for one map

    Parameters
    ----------
    pad : str
        'dorsal', 'plantar' or 'cuff'
    movement : str
        'static' or 'dynamic'
    sport : str
        e.g. 'Ski', 'Court', 'TrailRunning', 'WorkWear', 'Cycling'

    Returns
    -------
    scale : dict
        floor, low, high and vmax [kPa]

    """
    group = scaleGroup(pad, movement, sport)
    scale = PRESSURE_RANGES[(pad, movement, group)]
    return scale


class ZoneNorm(Normalize):
    """
    Piecewise-linear colour norm: floor, low, high, vmax -> 0, 1/3, 2/3, 1.
    Note: a class because matplotlib needs a Normalize subclass for a norm
    """

    def __init__(self, floor, low, high, vmax, clip=False):
        super().__init__(vmin=floor, vmax=vmax, clip=clip)
        self._x = [floor, low, high, vmax]

    def __call__(self, value, clip=None):
        v = np.ma.asarray(value, dtype=float)
        v_filled = v.filled(np.nan)
        # Values just outside the range map just outside 0..1, so the
        # colour map draws them in its under / over colours
        out = np.interp(v_filled, self._x, [0, 1/3, 2/3, 1], left=-0.01, right=1.01)
        v_mask = np.ma.getmaskarray(v)
        return np.ma.masked_array(out, mask=v_mask)

    def inverse(self, value):
        return np.interp(value, [0, 1/3, 2/3, 1], self._x)


def pressureScale(floor, low, high, vmax, blend=0.0, **_):
    """
    Colour map, norm and colour-bar ticks for a three-zone pressure map

    Parameters
    ----------
    floor : float
        sensor noise floor [kPa]
    low : float
        insufficient / optimal cut-off [kPa]
    high : float
        optimal / excessive cut-off [kPa]
    vmax : float
        top of the colour bar [kPa]
    blend : float
        0 = hard colour step at each cut-off. Above 0, the colours of
        neighbouring zones blend over +/- blend (in colour-bar units; each
        zone is 1/3) around each cut-off, e.g. 0.04 = the last and first 12%
        of the neighbouring zones. The cut-off itself stays at the middle of
        the blend, so the zones are unchanged; only values close to a
        cut-off show an in-between colour.

    Returns
    -------
    cmap : matplotlib colormap
        three-zone colour map
    norm : ZoneNorm
        maps kPa to the colour map
    ticks : list
        floor, low, high, vmax [kPa]

    """
    # A tiny blend stands in for 0 so neighbouring nodes never share a position
    b = max(float(blend), 1e-3)
    c = ZONE_COLOURS
    nodes = [(0, c['insufficient'][0]), (1/3 - b, c['insufficient'][1]),
             (1/3 + b, c['optimal'][0]), (2/3 - b, c['optimal'][1]),
             (2/3 + b, c['excessive'][0]), (1, c['excessive'][1])]
    cmap = LinearSegmentedColormap.from_list('pressure3zone', nodes, N=768)
    cmap.set_bad(NO_SENSOR)
    cmap.set_under(BELOW_FLOOR)
    cmap.set_over(OVER)
    norm = ZoneNorm(floor, low, high, vmax)
    ticks = [floor, low, high, vmax]
    return [cmap, norm, ticks]


def outlineMask(valid, upsample=24, rowSigma=OUTLINE_ROW_SIGMA, corner=OUTLINE_CORNER):
    """
    Smooth insole outline at high resolution from a sensel layout.

    The medial and lateral edge of each sensel row are smoothed along the
    length of the insole (Gaussian over rowSigma rows) and joined with a
    cubic spline, so the stepped sensel edge becomes a continuous curve. Toe
    and heel corners are then rounded by blurring the mask and keeping what
    stays above half.

    Parameters
    ----------
    valid : numpy array (RxC) of bool
        True where the pad has a sensor
    upsample : int
        high-resolution pixels per sensel
    rowSigma : float
        smoothing of the edge along the insole [sensel rows]
    corner : float
        rounding of the toe and heel corners [sensels]

    Returns
    -------
    mask : numpy array (R*upsample x C*upsample) of bool
        True inside the smooth outline

    """
    R, C = valid.shape
    u = upsample
    rowHasSensor = valid.any(1)
    rows = np.nonzero(rowHasSensor)[0]
    # Edges of each row, at the outer side of the edge sensels
    left = []; right = []
    for jj in rows:
        cols = np.nonzero(valid[jj])[0]
        left.append(cols.min() - 0.5)
        right.append(cols.max() + 0.5)
    left = ndi.gaussian_filter1d(np.array(left), rowSigma, mode='nearest')
    right = ndi.gaussian_filter1d(np.array(right), rowSigma, mode='nearest')
    # High-resolution pixel centres in sensel units
    yy = (np.arange(R * u) + 0.5) / u - 0.5
    xx = (np.arange(C * u) + 0.5) / u - 0.5
    yc = np.clip(yy, rows.min(), rows.max())
    leftSpline = CubicSpline(rows, left)
    rightSpline = CubicSpline(rows, right)
    lh = leftSpline(yc)
    rh = rightSpline(yc)
    inLen = (yy >= rows.min() - 0.5) & (yy <= rows.max() + 0.5)
    mask = (xx[None] >= lh[:, None]) & (xx[None] <= rh[:, None]) & inLen[:, None]
    if corner > 0:
        maskBlur = ndi.gaussian_filter(mask.astype(float), corner * u, mode='constant')
        mask = maskBlur >= 0.5
    return mask


def smoothMap(m, upsample=24, sigma=0.0):
    """
    Smooth a sensel map for display.

    sigma > 0 first blurs the map over neighbouring sensels (Gaussian
    normalized convolution, no-sensor cells ignored): sensel-to-sensel noise
    and one-sensel zones disappear, but peaks are lowered. A cubic spline
    through the sensel centres then upsamples the map. Spline overshoot is
    clipped to 0 .. the map's own maximum. Insoles (pads with no-sensor
    cells) get a smooth insole outline (outlineMask) instead of the stepped
    sensel edge. Display only: compute outcomes from the raw map.

    Parameters
    ----------
    m : numpy array (RxC)
        pressure map [kPa]; NaN = no sensor
    upsample : int
        high-resolution pixels per sensel
    sigma : float
        blur [sensels]; 0 = no blur

    Returns
    -------
    up : numpy array (R*upsample x C*upsample)
        smoothed map [kPa]; NaN outside the pad outline

    """
    m = np.asarray(m, dtype=float)
    valid = ~np.isnan(m)
    if not valid.any():
        return np.full((m.shape[0] * upsample, m.shape[1] * upsample), np.nan)
    if sigma > 0:
        # Normalized convolution: blur the values and the sensor layout
        # separately and divide, so no-sensor cells do not drag edges to 0
        validBlur = ndi.gaussian_filter(valid.astype(float), sigma, mode='constant')
        mZeroed = np.where(valid, m, 0)
        mBlur = ndi.gaussian_filter(mZeroed, sigma, mode='constant')
        mRatio = mBlur / np.maximum(validBlur, 1e-9)
        m = np.where(valid, mRatio, np.nan)
    # Fill no-sensor cells with the nearest sensel so the spline does not dip
    # at the outline
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = m[tuple(idx)]
    up = ndi.zoom(filled, upsample, order=3, grid_mode=True, mode='nearest')
    up = np.clip(up, 0, filled.max())
    if not valid.all():
        outline = outlineMask(valid, upsample)
        up[~outline] = np.nan
    return up


def zeroColorbar(cb, ticks):
    """
    Label a pressure colour bar from 0. The sensor-floor tick is dropped and
    '0' is written at the tip of the lower (below-floor) triangle, so the
    scale reads 0, low, high, max. Values between 0 and the floor are not
    measured; they share the palest grey.

    Parameters
    ----------
    cb : matplotlib colorbar
        colour bar drawn with extend='both'
    ticks : list
        floor, low, high, vmax [kPa] from pressureScale

    Returns
    -------
    None.

    """
    cb.set_ticks(list(ticks[1:]))
    cb.ax.tick_params(length=0)
    # Match the 0 to the other tick labels: same font size, same gap
    labels = cb.ax.get_yticklabels()
    size = 10
    if labels:
        size = labels[0].get_fontsize()
    ext = 0.05      # matplotlib's default triangle length, as a fraction of the bar
    if isinstance(cb.extendfrac, float):
        ext = cb.extendfrac
    majorTicks = cb.ax.yaxis.get_major_ticks()
    pad = 3.5       # matplotlib's default tick label gap [pt]
    if majorTicks:
        pad = majorTicks[0].get_pad()
    off = ScaledTranslation(pad / 72, 0, cb.ax.figure.dpi_scale_trans)
    cb.ax.text(1.0, -ext, '0', transform=cb.ax.transAxes + off, ha='left', va='center',
               fontsize=size, clip_on=False)


def pressureColorbar(ax, im, ticks):
    """
    Add the standard pressure colour bar (labelled from 0) beside a map

    Parameters
    ----------
    ax : matplotlib axes
        axes holding the map
    im : matplotlib image
        the drawn map
    ticks : list
        floor, low, high, vmax [kPa] from pressureScale

    Returns
    -------
    cb : matplotlib colorbar
        the colour bar

    """
    cb = ax.figure.colorbar(im, ax=ax, extend='both', shrink=0.75, format='%g', pad=0.03)
    cb.set_label('kPa'); cb.outline.set_visible(False)
    zeroColorbar(cb, ticks)
    return cb


def plotPressureMap(ax, m, scale, smooth=True, contours=False, colorbar=True, upsample=24,
                    blend=None, sigma=None):
    """
    Draw one pressure map on the three-zone scale (plantar insoles, or any
    pad drawn as recorded)

    Parameters
    ----------
    ax : matplotlib axes
        axes to draw on
    m : numpy array (RxC)
        pressure map [kPa]; 0 = below the sensor floor, NaN = no sensor
    scale : dict
        cut-offs from scaleFor
    smooth : bool
        True = blurred and spline-smoothed (presentations), False = raw
        sensel squares (checking)
    contours : bool
        thin lines at the low and high cut-offs (smoothed maps only). Off by
        default: the hue change already marks each zone
    colorbar : bool
        add the colour bar
    upsample : int
        high-resolution pixels per sensel
    blend : float
        soft colour transition at the cut-offs (see pressureScale). Default
        BLEND_DEFAULT for smoothed maps, 0 (hard steps) for raw sensels
    sigma : float
        blur [sensels]. Default SIGMA_DEFAULT for smoothed maps, 0 for raw

    Returns
    -------
    im : matplotlib image
        the drawn map, so a shared colour bar can be added by the caller

    """
    if blend is None:
        blend = 0.0
        if smooth:
            blend = BLEND_DEFAULT
    if sigma is None:
        sigma = 0.0
        if smooth:
            sigma = SIGMA_DEFAULT
    [cmap, norm, ticks] = pressureScale(**scale, blend=blend)
    if smooth:
        data = smoothMap(m, upsample, sigma)
    else:
        data = np.asarray(m, dtype=float)
    data = np.ma.masked_invalid(data)
    im = ax.imshow(data, cmap=cmap, norm=norm, interpolation='nearest', aspect='equal')
    if smooth and contours:
        ax.contour(data, levels=[scale['low'], scale['high']], colors='#3a3a3a',
                   linewidths=0.6, alpha=0.55)
    ax.set_axis_off()
    if colorbar:
        pressureColorbar(ax, im, ticks)
    return im


def insoleLayout():
    """
    Sensor layout of the XSENSOR 31 x 9 insole (left and right are the same)

    Returns
    -------
    valid : numpy array (31x9) of bool
        True where the insole has a sensor

    """
    valid = np.zeros((31, 9), bool)
    for jj, (first, last) in enumerate(INSOLE_ROWS):
        valid[jj, first:last + 1] = True
    return valid


def plotDorsalOnFoot(ax, m, scale, ankleRow='first', sigma=None, blend=None,
                     colorbar=True, upsample=24, res=24, **_):
    """
    Draw an 18 x 10 dorsal map curved over the instep of a top-view foot,
    toes up.

    The foot is the same outline as the plantar maps (outlineMask of the
    XSENSOR insole layout), so dorsal and plantar figures match. The
    smoothed pad map is warped into a tapered region that is wider at the
    forefoot, narrower at the ankle, and bowed at the toe end. A dashed oval
    marks where the leg meets the foot. Illustrative only (smoothed and
    warped).

    Parameters
    ----------
    ax : matplotlib axes
        axes to draw on
    m : numpy array (18x10)
        dorsal pressure map [kPa]
    scale : dict
        cut-offs from scaleFor
    ankleRow : str
        'first' if row 1 of the pad is at the ankle (BOA exports: the top of
        the raw pad image is the ankle), 'last' if at the toes
    sigma : float
        blur [sensels]; default SIGMA_DEFAULT
    blend : float
        soft colour transition at the cut-offs; default BLEND_DEFAULT
    colorbar : bool
        add the colour bar
    upsample : int
        high-resolution pixels per pad sensel
    res : int
        high-resolution pixels per insole sensel for the foot outline

    Returns
    -------
    im : matplotlib image
        the drawn map

    """
    if blend is None:
        blend = BLEND_DEFAULT
    if sigma is None:
        sigma = SIGMA_DEFAULT
    [cmap, norm, ticks] = pressureScale(**scale, blend=blend)
    sm = smoothMap(m, upsample, sigma)
    if ankleRow == 'first':
        # Flip so the toes are at the top, like the plantar maps
        sm = sm[::-1]
    R, C = sm.shape
    layout = insoleLayout()
    foot = outlineMask(layout, res)
    H = foot.shape[0] / res; W = foot.shape[1] / res
    # Pixel centres in insole sensel units, matching imshow of a sensel map
    # (sensel centres at integers)
    ys = (np.arange(foot.shape[0]) + 0.5) / res - 0.5
    xs = (np.arange(foot.shape[1]) + 0.5) / res - 0.5
    X, Y = np.meshgrid(xs, ys)
    #______________________________________________________________________
    # Warp: position of every foot pixel in the pad
    d = DORSAL_REGION
    # 1: fraction of the way from the toe end to the ankle end (straight ends)
    t0 = np.clip((Y - d['y0']) / (d['y1'] - d['y0']), 0, 1)
    # 2: across the pad, -1 .. 1, from the tapering centre line and width
    centre = d['x0'] + (d['x1'] - d['x0']) * t0
    halfWidth = 0.5 * (d['w0'] + (d['w1'] - d['w0']) * t0)
    u = (X - centre) / halfWidth
    uClip = np.clip(u, -1, 1)
    # 3: bow the toe end forward in the middle of the pad
    yTop = d['y0'] - d['toeCurve'] * (1 - uClip ** 2)
    t = (Y - yTop) / (d['y1'] - yTop)
    inside = (t >= 0) & (t <= 1) & (np.abs(u) <= 1)
    # Round the pad corners
    insideBlur = ndi.gaussian_filter(inside.astype(float), 0.4 * res)
    inside = (insideBlur >= 0.5) & foot
    # 4: sample the smoothed pad map at those positions
    rr = np.clip(t, 0, 1) * (R - 1)
    cc = (uClip + 1) / 2 * (C - 1)
    smFilled = np.nan_to_num(sm)
    img = ndi.map_coordinates(smFilled, [rr, cc], order=1)
    #______________________________________________________________________
    # Draw: foot fill, pad map, outline, leg, labels
    ext = (-0.5, W - 0.5, H - 0.5, -0.5)
    footFill = np.ma.masked_array(np.ones(foot.shape), ~foot)
    ax.imshow(footFill, cmap=ListedColormap([BODY_FILL]), extent=ext, zorder=0)
    padImg = np.ma.masked_array(img, ~inside)
    im = ax.imshow(padImg, cmap=cmap, norm=norm, extent=ext, interpolation='bilinear', zorder=1)
    # Pad the grid by one pixel so the outline closes where the foot touches
    # the edge of its grid
    footPad = np.pad(foot.astype(float), 1)
    xp = np.r_[xs[0] - 1/res, xs, xs[-1] + 1/res]
    yp = np.r_[ys[0] - 1/res, ys, ys[-1] + 1/res]
    ax.contour(xp, yp, footPad, levels=[0.5], colors=OUTLINE_GREY, linewidths=1.0, zorder=2)
    ax.add_patch(Ellipse((LEG[0], LEG[1]), LEG[2], LEG[3], fill=False, ec=OUTLINE_GREY, lw=1.0,
                         ls=(0, (3, 2)), zorder=2))
    ax.text(LEG[0], LEG[1], 'leg', ha='center', va='center', fontsize=7.5, color=LABEL_GREY, zorder=3)
    ax.text((W - 1) / 2, -1.0, 'toes', ha='center', va='bottom', fontsize=8, color=LABEL_GREY)
    ax.text((W - 1) / 2, H - 0.2, 'heel', ha='center', va='top', fontsize=8, color=LABEL_GREY)
    ax.set_xlim(-0.8, W - 0.2); ax.set_ylim(H + 1.2, -2.2)
    ax.set_aspect('equal'); ax.set_axis_off()
    if colorbar:
        pressureColorbar(ax, im, ticks)
    return im


def plotCuffOnLeg(ax, m, scale, padUp='toe', sigma=None, blend=None, colorbar=True,
                  upsample=24, **_):
    """
    Draw a cuff map (an XSENSOR insole pad worn against the shin or calf) on
    a front view of the lower leg, knee at the top and ankle at the bottom,
    so it is not mistaken for a plantar map. The pad keeps its real sensor
    outline. Illustrative only (smoothed).

    Parameters
    ----------
    ax : matplotlib axes
        axes to draw on
    m : numpy array (31x9)
        cuff pressure map [kPa]; NaN = no sensor
    scale : dict
        cut-offs from scaleFor
    padUp : str
        which end of the insole pad points to the knee: 'toe' (row 1 up, as
        in the raw pad image; confirmed for the Ski cuff studies) or 'heel'
    sigma : float
        blur [sensels]; default SIGMA_DEFAULT
    blend : float
        soft colour transition at the cut-offs; default BLEND_DEFAULT
    colorbar : bool
        add the colour bar
    upsample : int
        high-resolution pixels per sensel

    Returns
    -------
    im : matplotlib image
        the drawn map

    """
    if blend is None:
        blend = BLEND_DEFAULT
    if sigma is None:
        sigma = SIGMA_DEFAULT
    [cmap, norm, ticks] = pressureScale(**scale, blend=blend)
    mm = np.asarray(m, float)
    if padUp == 'heel':
        mm = mm[::-1]
    R, C = mm.shape
    sm = smoothMap(mm, upsample, sigma)
    cx = (C - 1) / 2
    # Leg edges: a spline through LEG_EDGE, mirrored about the pad centre
    edgeY = [pt[0] for pt in LEG_EDGE]
    edgeX = [pt[1] for pt in LEG_EDGE]
    yy = np.linspace(edgeY[0], edgeY[-1], 400)
    edgeSpline = CubicSpline(edgeY, edgeX)
    right = edgeSpline(yy)
    left = 2 * cx - right
    ax.fill_betweenx(yy, left, right, color=BODY_FILL, lw=0, zorder=0)
    ax.plot(left, yy, color=OUTLINE_GREY, lw=1.0, zorder=2)
    ax.plot(right, yy, color=OUTLINE_GREY, lw=1.0, zorder=2)
    ax.add_patch(Ellipse((cx, edgeY[0] + 1.2), 6.0, 4.2, fill=False, ec=OUTLINE_GREY, lw=1.0,
                         ls=(0, (3, 2)), zorder=2))
    im = ax.imshow(sm, cmap=cmap, norm=norm, extent=(-0.5, C - 0.5, R - 0.5, -0.5),
                   interpolation='bilinear', zorder=1)
    ax.text(cx, edgeY[0] + 1.2, 'knee', ha='center', va='center', fontsize=7.5, color=LABEL_GREY, zorder=3)
    ax.text(cx, edgeY[-1] + 0.8, 'ankle', ha='center', va='top', fontsize=8, color=LABEL_GREY)
    ax.text(cx, edgeY[0] - 1.2, 'lower leg', ha='center', va='bottom', fontsize=8, color=LABEL_GREY)
    ax.set_xlim(2 * cx - 12.6, 12.6); ax.set_ylim(edgeY[-1] + 3.0, edgeY[0] - 3.2)
    ax.set_aspect('equal'); ax.set_axis_off()
    if colorbar:
        pressureColorbar(ax, im, ticks)
    return im


# ______________________________________________________________________________
# Sensel quality control: flag readings that are almost certainly measurement
# errors and impute them from neighbouring sensels (see cleanFrames). Rules:
# 1 dead line between loaded lines (1b weak line), 2 hole, 3 spike,
# 4 saturated, 5 dead throughout, 6 glitch frame (whole frame set to NaN).
# Note: the rules work on whole (frames x rows x cols) arrays rather than
# frame-by-frame loops, for speed: trials run to 30,000+ frames
SATURATION = 1700.0            # sensor maximum [kPa] (256 psi)
LINE_BRACKETED = 0.6           # rule 1: share of the line with loaded sensels directly on both sides
WEAK_LINE_RATIO = 0.35         # rule 1b: line reads < 35% of each line either side (median frame)
WEAK_LINE_MIN_FRAMES = 20      # rule 1b: judged on >= 20 frames (and >= 5% of the trial)
LINE_MAX_RUN = 2               # rule 1: up to 2 adjacent dead lines
LINE_MIN_SENSELS = 3           # rule 1: a line needs >= 3 sensels to be judged
GROUP_MAX = 3                  # rules 2-3: largest group treated as an error [sensels]
HOLE_RING_MIN = 2.0            # rule 2: ring median >= 2x floor
HOLE_ENCLOSED = 1.0            # rule 2: share of the ring that is loaded sensels
SPIKE_RATIO = 3.0              # rule 3: value >= 3x ring 75th percentile
SPIKE_MIN = 5.0                # rule 3: value >= 5x floor
SPIKE_RING_KNOWN = 0.75        # rule 3: share of the ring that must be good sensels
GLITCH_LOADED = 0.8            # rule 6: >= 80% of the pad's sensels loaded at once ...
GLITCH_RATIO = 10.0            # ... at >= 10x the trial's typical loaded-sensel pressure
GLITCH_ABS = {'dorsal': 200.0, 'plantar': 400.0}   # ... or a median above this [kPa]
CHUNK = 3000                   # frames per block (memory)

# Groups are 8-connected within a frame only (never across frames)
STRUCT = np.zeros((3, 3, 3), bool)
STRUCT[1] = True

# The 8 neighbour offsets (row, col) around a sensel
OFFS = []
for dr in (-1, 0, 1):
    for dc in (-1, 0, 1):
        if (dr, dc) != (0, 0):
            OFFS.append((dr, dc))


def padEdges(a, fill):
    """
    Pad every frame by one cell on each side, so neighbour look-ups at the
    pad edge do not wrap or fail

    Parameters
    ----------
    a : numpy array (TxRxC)
        frames
    fill : float/int/bool
        value for the added cells

    Returns
    -------
    numpy array (Tx(R+2)x(C+2))
        padded frames

    """
    return np.pad(a, ((0, 0), (1, 1), (1, 1)), constant_values=fill)


def deadLines(m, valid, loaded):
    """
    Rules 1, 1b and 5 on rows. Run it on the transposed arrays for columns.

    Parameters
    ----------
    m : numpy array (TxRxC)
        pressure frames [kPa]
    valid : numpy array (TxRxC) of bool
        True where the pad has a sensor
    loaded : numpy array (TxRxC) of bool
        True where a sensor reads at or above the floor (and below saturation)

    Returns
    -------
    lineFlags : numpy array (TxRxC) of bool
        sensels flagged as a dead or weak line
    dead : numpy array (R) of bool
        rows dead or weak throughout the trial

    """
    T, R, C = m.shape
    nValid = valid.sum(2)                   # sensels per line
    nLoad = loaded.sum(2)                   # loaded sensels per line, per frame
    zero = (nLoad == 0) & (nValid >= LINE_MIN_SENSELS)
    lineBad = np.zeros((T, R), bool)
    #__________________________________________________________________________
    # Rule 1: dead line (or 2 adjacent) between loaded lines
    for run in range(1, LINE_MAX_RUN + 1):
        for jj in range(1, R - run):
            # Bracketed: this line's sensels with a loaded sensel directly on
            # both sides
            br = loaded[:, jj - 1, :] & loaded[:, jj + run, :] & valid[0, jj, :]
            nBracketed = br.sum(1)
            allZero = zero[:, jj:jj + run].all(1)
            hit = allZero & (nBracketed >= LINE_BRACKETED * nValid[0, jj])
            lineBad[:, jj:jj + run] |= hit[:, None]
    #__________________________________________________________________________
    # Rule 5: never loaded in the trial and flagged at least once -> dead in
    # every frame
    neverLoaded = nLoad.max(0) == 0
    dead = lineBad.any(0) & neverLoaded
    #__________________________________________________________________________
    # Rule 1b: weak line - reads < WEAK_LINE_RATIO of each of the lines
    # either side, in the typical frame where both of those are loaded (a
    # partly failed trace)
    x = np.where(valid, m, 0)
    for jj in range(1, R - 1):
        cols = valid[0, jj - 1] & valid[0, jj] & valid[0, jj + 1]
        if cols.sum() < LINE_MIN_SENSELS:
            continue
        up = x[:, jj - 1, cols].sum(1)
        mid = x[:, jj, cols].sum(1)
        dn = x[:, jj + 1, cols].sum(1)
        upLoaded = loaded[:, jj - 1, cols].mean(1) >= 0.5
        dnLoaded = loaded[:, jj + 1, cols].mean(1) >= 0.5
        both = upLoaded & dnLoaded
        if both.sum() >= max(WEAK_LINE_MIN_FRAMES, 0.05 * T):
            # Compared against each side separately, so a line next to a
            # real narrow ridge (e.g. a strap edge) is not mistaken for a
            # weak one
            sideMin = np.minimum(up[both], dn[both])
            ratio = mid[both] / sideMin
            if np.median(ratio) < WEAK_LINE_RATIO:
                dead[jj] = True
    lineBad[:, dead] = True
    lineFlags = lineBad[:, :, None] & valid
    return [lineFlags, dead]


def ringStats(comp, vals, known):
    """
    Describe the ring of cells around each small group of flagged cells.

    Each 8-connected group of comp (within one frame) with <= GROUP_MAX cells
    gets: the number of ring positions, how many of those are known good
    sensels, and the median and 75th percentile of the good ones.

    Parameters
    ----------
    comp : numpy array (TxRxC) of bool
        candidate cells
    vals : numpy array (TxRxC)
        pressure [kPa]; NaN where not a good sensel
    known : numpy array (TxRxC) of bool
        good sensels

    Returns
    -------
    lab : numpy array (TxRxC) of int
        group labels
    cell : numpy array (TxRxC) of bool
        cells in a small group
    st : dataframe
        n, nKnown, med, p75 per group, indexed by label

    """
    lab, n = ndi.label(comp, structure=STRUCT)
    empty = pd.DataFrame(columns=['n', 'nKnown', 'med', 'p75'])
    if n == 0:
        return [lab, np.zeros_like(comp), empty]
    size = np.bincount(lab.ravel(), minlength=n + 1)
    small = size <= GROUP_MAX
    small[0] = False                       # label 0 is the background
    cell = small[lab]
    if not cell.any():
        return [lab, cell, empty]
    labP = padEdges(lab, -1)
    valP = padEdges(vals, np.nan)
    knownP = padEdges(known, False)
    idxP = np.arange(labP.size).reshape(labP.shape)
    t, r, c = np.nonzero(cell)
    L = lab[t, r, c]
    # Collect every neighbour of every group cell that is not in the group
    parts = []
    for dr, dc in OFFS:
        rr = r + 1 + dr; cc = c + 1 + dc
        out = labP[t, rr, cc] != L
        parts.append(pd.DataFrame({'comp': L[out], 'k': idxP[t[out], rr[out], cc[out]],
                                   'known': knownP[t[out], rr[out], cc[out]],
                                   'v': valP[t[out], rr[out], cc[out]]}))
    d = pd.concat(parts)
    # A ring cell next to two cells of the same group is counted once
    d = d.drop_duplicates(['comp', 'k'])
    g = d.groupby('comp')
    dKnown = d[d['known']]
    kv = dKnown.groupby('comp')['v']
    st = pd.DataFrame({'n': g.size(), 'nKnown': g['known'].sum()})
    st['med'] = kv.median()
    st['p75'] = kv.quantile(0.75)
    return [lab, cell, st]


def chunkFlags(m, valid, floor, bad):
    """
    Rules 2, 3 and 4 on one block of frames

    Parameters
    ----------
    m : numpy array (TxRxC)
        pressure frames [kPa]
    valid : numpy array (TxRxC) of bool
        True where the pad has a sensor
    floor : float
        sensor floor [kPa]
    bad : numpy array (TxRxC) of bool
        cells already flagged (dead lines)

    Returns
    -------
    hole : numpy array (TxRxC) of bool
        rule 2
    spike : numpy array (TxRxC) of bool
        rule 3
    sat : numpy array (TxRxC) of bool
        rule 4

    """
    #__________________________________________________________________________
    # Rule 4: saturated
    sat = valid & (m >= SATURATION)
    bad = bad | sat
    known = valid & ~bad
    vals = np.where(known, m, np.nan)

    #__________________________________________________________________________
    # Rule 2: holes - small unloaded groups fully enclosed by loaded sensels
    low = known & (m < floor)
    [lab, cell, st] = ringStats(low, vals, known)
    hole = np.zeros_like(low)
    if len(st):
        enclosed = st['nKnown'] >= HOLE_ENCLOSED * st['n']
        ringLoaded = st['med'] >= HOLE_RING_MIN * floor
        okComp = st.index[enclosed & ringLoaded]
        hole = cell & np.isin(lab, okComp)

    #__________________________________________________________________________
    # Rule 3: spikes. Pre-select cells >= SPIKE_RATIO x the median of their
    # good neighbours, then test each small group against the ring around it
    vP = padEdges(vals, np.nan)
    T, R, C = m.shape
    nb = []
    for dr, dc in OFFS:
        nb.append(vP[:, 1 + dr:1 + dr + R, 1 + dc:1 + dc + C])
    nb = np.stack(nb)
    with np.errstate(all='ignore'):
        nMed = np.nanmedian(nb, axis=0)
    nMed = np.where(np.isnan(nMed), 0, nMed)
    nRef = np.maximum(nMed, floor)
    cand = known & (m >= SPIKE_MIN * floor) & (m >= SPIKE_RATIO * nRef)
    spike = np.zeros_like(cand)
    if cand.any():
        [lab, cell, st] = ringStats(cand, vals, known & ~cand)
        if len(st):
            # Only inside a loaded area with a mostly good ring: a lone
            # contact on an unloaded background is a real point contact
            ringMed = st['med'].fillna(0)
            ok = (ringMed >= floor) & (st['nKnown'] >= SPIKE_RING_KNOWN * st['n'])
            ringP75 = st['p75'].fillna(0).to_numpy()
            ref = np.where(ok, np.maximum(ringP75, floor), np.inf)
            refMap = np.full(lab.max() + 1, np.inf)
            refMap[st.index.to_numpy()] = ref
            spike = cell & (m >= SPIKE_RATIO * refMap[lab])
    return [hole, spike, sat]


def inpaintSensels(m, bad, valid):
    """
    Fill flagged cells from good neighbours. Each pass fills every flagged
    cell that touches a known value with the distance-weighted mean of those
    neighbours (diagonals weighted 1/sqrt(2)), so groups and lines fill from
    the outside inwards.

    Parameters
    ----------
    m : numpy array (TxRxC)
        pressure frames [kPa]
    bad : numpy array (TxRxC) of bool
        cells to impute
    valid : numpy array (TxRxC) of bool
        True where the pad has a sensor

    Returns
    -------
    out : numpy array (TxRxC)
        frames with the flagged cells imputed

    """
    x = np.where(valid & ~bad, m, np.nan).astype(float)
    frameHasBad = bad.any((1, 2))
    frames = np.nonzero(frameHasBad)[0]
    if not len(frames):
        return m
    xs = x[frames]
    todo = bad[frames].copy()
    R, C = m.shape[1:]
    weights = []
    for dr, dc in OFFS:
        if dr == 0 or dc == 0:
            weights.append(1.0)
        else:
            weights.append(1 / np.sqrt(2))
    for kk in range(max(R, C)):
        if not todo.any():
            break
        p = padEdges(xs, np.nan)
        s = np.zeros_like(xs); n = np.zeros_like(xs)
        for (dr, dc), wt in zip(OFFS, weights):
            v = p[:, 1 + dr:1 + dr + R, 1 + dc:1 + dc + C]
            ok = ~np.isnan(v)
            s += np.where(ok, v * wt, 0)
            n += ok * wt
        fill = todo & (n > 0)
        xs[fill] = s[fill] / n[fill]
        todo &= ~fill
    out = m.astype(float).copy()
    blk = out[frames]
    badBlk = bad[frames]
    blk[badBlk] = xs[badBlk]
    out[frames] = blk
    return out


def glitchFrames(m, valid, floor):
    """
    Rule 6: frames where nearly the whole pad jumps at once to an impossible
    level (an electrical artefact, not loading)

    Parameters
    ----------
    m : numpy array (TxRxC)
        pressure frames [kPa]
    valid : numpy array (TxRxC) of bool
        True where the pad has a sensor
    floor : float
        sensor floor [kPa]; below 1 kPa is taken as a dorsal pad

    Returns
    -------
    glitch : numpy array (T) of bool
        glitch frames

    """
    T = len(m)
    v = np.where(valid, m, np.nan).reshape(T, -1)
    lo = v >= floor
    nSensors = valid.reshape(T, -1).sum(1)
    share = lo.sum(1) / np.maximum(nSensors, 1)
    vLoaded = np.where(lo, v, np.nan)
    with np.errstate(all='ignore'):
        med = np.nanmedian(vLoaded, axis=1)
    med = np.nan_to_num(med)
    # Typical loaded-sensel pressure over the frames with any load
    typical = 0
    if (med > 0).any():
        typical = np.median(med[med > 0])
    absMax = GLITCH_ABS['plantar']
    if floor < 1:
        absMax = GLITCH_ABS['dorsal']
    tooHigh = (med >= GLITCH_RATIO * typical) | (med >= absMax)
    glitch = (share >= GLITCH_LOADED) & tooHigh
    return glitch


def cleanFrames(frames, floor):
    """
    Flag and impute erroneous sensels in a trial (rules 1-6 above)

    Parameters
    ----------
    frames : numpy array (TxRxC)
        pressure frames [kPa]; NaN = no sensor
    floor : float
        sensor floor [kPa] (dorsal 0.69, plantar / cuff 6.895)

    Returns
    -------
    clean : numpy array (TxRxC) float32
        frames with flagged sensels imputed; below-floor set to 0; glitch
        frames NaN
    flags : numpy array (TxRxC) uint8
        0 ok, 1 dead line, 2 hole, 3 spike, 4 saturated, 5 glitch frame
    report : dict
        sensel-frame counts per rule, rows / columns dead throughout
        (1-based), glitch frames and the share of readings changed

    """
    m = np.asarray(frames, dtype=np.float32).copy()
    valid = ~np.isnan(m)
    glitch = glitchFrames(m, valid, floor)
    # Judge the other rules without the glitch frames
    m[glitch] = np.where(valid[glitch], 0, np.nan)
    loaded = valid & (m >= floor) & (m < SATURATION)
    #__________________________________________________________________________
    # Rules 1, 1b, 5 on rows, then on columns (transposed)
    [rows, deadR] = deadLines(m, valid, loaded)
    mT = m.transpose(0, 2, 1)
    validT = valid.transpose(0, 2, 1)
    loadedT = loaded.transpose(0, 2, 1)
    [cols, deadC] = deadLines(mT, validT, loadedT)
    cols = cols.transpose(0, 2, 1)
    line = rows | cols
    #__________________________________________________________________________
    # Rules 2-4 in blocks of frames (memory)
    hole = np.zeros_like(line); spike = np.zeros_like(line); sat = np.zeros_like(line)
    for ii in range(0, len(m), CHUNK):
        s = slice(ii, ii + CHUNK)
        [hole[s], spike[s], sat[s]] = chunkFlags(m[s], valid[s], floor, line[s])
    # Rule 5 for single sensels / small groups
    deadSensel = hole.any(0) & ~loaded.any(0)
    hole |= deadSensel[None] & valid & ~line
    #__________________________________________________________________________
    # Flag codes: the first rule listed wins where rules overlap
    flags = np.zeros(m.shape, np.uint8)
    for code, f in ((4, sat), (3, spike), (2, hole), (1, line)):
        flags[f & (flags == 0)] = code
    clean = inpaintSensels(m, flags > 0, valid).astype(np.float32)
    clean[valid & (clean < floor)] = 0
    clean[glitch] = np.nan
    flags[glitch] = np.where(valid[glitch], 5, 0)
    #__________________________________________________________________________
    # Report
    nValid = int(valid.sum())
    deadRows = []
    for jj in np.nonzero(deadR)[0]:
        deadRows.append(int(jj) + 1)
    deadCols = []
    for jj in np.nonzero(deadC)[0]:
        deadCols.append(int(jj) + 1)
    frameFlagged = (flags > 0).any((1, 2))
    report = {'frames': len(m), 'sensel_frames': nValid,
              'dead_line': int((flags == 1).sum()), 'hole': int((flags == 2).sum()),
              'spike': int((flags == 3).sum()), 'saturated': int((flags == 4).sum()),
              'dead_rows_throughout': deadRows,
              'dead_cols_throughout': deadCols,
              'glitch_frames': int(glitch.sum()),
              'frames_with_flags_pct': float(frameFlagged.mean() * 100)}
    nChanged = report['dead_line'] + report['hole'] + report['spike'] + report['saturated']
    report['flagged_pct'] = 100 * nChanged / max(nValid, 1)
    return [clean, flags, report]


# ______________________________________________________________________________
# Presentation pressure maps: per-file export
# One figure per trial, every pad in the trial (dorsal, plantar left/right):
#   static  -> time-averaged map of each pad.
#   dynamic -> each pad averaged over its own high-load frames (top 10% of
#              that pad's total load). In walking/running sports the dorsal
#              and plantar high-load frames mostly fall within 0.1 s of each
#              other, so each pad's own phase is enough.
#   dynamic, Snowboard / Cycling (CROSS_PHASE) -> the pads load at different
#              moments (toe vs heel side; downstroke vs upstroke), so the
#              figure has two rows, each drawing every pad over the same
#              frames: the plantar high-load frames, then the dorsal ones.
# Frames are cleaned first (cleanFrames) and drawn on the shared scales in
# the presentation style: plantar pads on the smoothed insole outline, dorsal
# pads on a top-view foot (pad row 1 = ankle), Ski cuff pads on a front view
# of the lower leg (pad row 1 = knee). Illustrative only: compute outcomes
# from the raw data.
UNIT_TO_KPA = {'kpa': 1.0, 'psi': 6.895, 'mmhg': 0.133322, 'kgf/cm2': 98.0665}
FLOOR = {'plantar': 6.895, 'cuff': 6.895, 'dorsal': 0.69}   # sensor floor [kPa]
CROSS_PHASE = ['Snowboard', 'Cycling']   # sports where dorsal and plantar peak at different times
TOP_PCT = 90                             # high-load frames = top 10% of total load
INK = '#1f1f1f'                          # titles
MUTED = '#6b6b6b'                        # row titles and footnote


def makePad(mat, kind, side='', units='psi', qc=True):
    """
    Prepare one pad's pressure frames for the presentation maps: convert to
    kPa, set cells with no sensor to NaN, zero readings below the sensor
    floor and clean erroneous sensels (cleanFrames).

    Parameters
    ----------
    mat : numpy array (TxRxC)
        pressure frames in the export's units, e.g. dorsalMat or
        RplantarMat from createTSmat (cells with no sensor are 0)
    kind : str
        'dorsal', 'plantar' or 'cuff'
    side : str
        'Left', 'Right' or ''
    units : str
        pressure units of the export (the Units column), e.g. 'psi'
    qc : bool
        clean the frames with cleanFrames

    Returns
    -------
    pad : dict
        kind, side, frames (numpy array TxRxC [kPa], NaN = no sensor),
        floor [kPa], qc (cleanFrames report, or None)

    """
    unitKey = str(units).strip().lower()
    if unitKey not in UNIT_TO_KPA:
        raise ValueError('Unknown pressure units for the pressure maps: ' + str(units))
    m = np.array(mat, dtype=np.float32) * UNIT_TO_KPA[unitKey]
    T, R, C = m.shape
    # Insole pads: cells outside the insole outline have no sensor
    if (R, C) == (31, 9):
        layout = insoleLayout()
        m[:, ~layout] = np.nan
    floor = FLOOR[kind]
    m[m < floor] = 0
    rep = None
    if qc:
        [m, qcFlags, rep] = cleanFrames(m, floor)
    pad = dict(kind=kind, side=side, frames=m, floor=floor, qc=rep)
    return pad


def padsFromTS(inputDC, qc=True):
    """
    Every pad in a trial read with createTSmat, ready for exportPressureMaps

    Parameters
    ----------
    inputDC : dataclass
        Created from the function "createTSmat"
    qc : bool
        clean the frames with cleanFrames

    Returns
    -------
    pads : list
        pad dicts from makePad: dorsal, then left and right plantar, for
        the pads present in the trial

    """
    # Later pads in an export share the first pad's Units column
    units = 'psi'
    if 'Units' in inputDC.fullDat.columns:
        units = inputDC.fullDat['Units'].iloc[0]
    pads = []
    if len(inputDC.dorsalMat) != 0:
        pads.append(makePad(inputDC.dorsalMat, 'dorsal', '', units, qc))
    if len(inputDC.LplantarMat) != 0:
        pads.append(makePad(inputDC.LplantarMat, 'plantar', 'Left', units, qc))
    if len(inputDC.RplantarMat) != 0:
        pads.append(makePad(inputDC.RplantarMat, 'plantar', 'Right', units, qc))
    return pads


def totalLoad(pads):
    """
    Summed load per frame over a list of pads from the same trial

    Parameters
    ----------
    pads : list
        pad dicts from makePad

    Returns
    -------
    total : numpy array (T)
        summed pressure per frame [kPa]

    """
    perPad = []
    for p in pads:
        T = len(p['frames'])
        flat = p['frames'].reshape(T, -1)
        perPad.append(np.nansum(flat, axis=1))
    total = np.sum(perPad, axis=0)
    return total


def highLoad(total, pct=TOP_PCT):
    """
    High-load frames: frames at or above a percentile of total load

    Parameters
    ----------
    total : numpy array (T)
        total load per frame
    pct : float
        percentile (90 = top 10% of frames)

    Returns
    -------
    numpy array (T) of bool
        True for high-load frames

    """
    cutoff = np.percentile(total, pct)
    return total >= cutoff


def meanMap(pad, frames=None):
    """
    Mean pressure map of a pad over a set of frames. Glitch frames (NaN)
    are left out of the mean.

    Parameters
    ----------
    pad : dict
        pad from makePad
    frames : numpy array (T) of bool
        frames to average (None = all)

    Returns
    -------
    out : numpy array (RxC)
        mean map [kPa]; below the floor set to 0

    """
    m = pad['frames']
    if frames is not None:
        m = m[frames]
    out = np.nanmean(m, axis=0)
    out[out < pad['floor']] = 0
    return out


def padLabel(p):
    """
    Panel title for a pad

    Parameters
    ----------
    p : dict
        pad from makePad

    Returns
    -------
    str
        'Dorsal', 'Cuff', or 'Plantar' plus its side

    """
    if p['kind'] == 'dorsal':
        return 'Dorsal'
    if p['kind'] == 'cuff':
        return 'Cuff'
    return ('Plantar ' + p['side']).strip()


def fileMaps(pads, sport, movement):
    """
    The maps to draw for one trial, by row (see the notes above
    UNIT_TO_KPA for the choice of frames)

    Parameters
    ----------
    pads : list
        pad dicts from makePad
    sport : str
        sport, e.g. 'Cycling'
    movement : str
        'static' or 'dynamic'

    Returns
    -------
    rows : list
        [(row title, [map per pad])]
    colTitles : list
        panel title per pad
    order : list
        pads in panel order: dorsal first, then by side

    """
    # Panel order: dorsal first, then the other pads by side
    dorsal = []; others = []
    for p in pads:
        if p['kind'] == 'dorsal':
            dorsal.append(p)
        else:
            others.append(p)
    dorsal = sorted(dorsal, key=lambda p: p['side'])
    others = sorted(others, key=lambda p: p['side'])
    order = dorsal + others
    colTitles = []
    for p in order:
        colTitles.append(padLabel(p))

    if movement == 'static':
        maps = []
        for p in order:
            maps.append(meanMap(p))
        return [[('time-averaged', maps)], colTitles, order]

    plantar = []
    for p in order:
        if p['kind'] == 'plantar':
            plantar.append(p)
    if sport in CROSS_PHASE and dorsal and plantar:
        # Every pad over the plantar high-load frames, then over the dorsal ones
        rows = []
        for name, ref in (('plantar', plantar), ('dorsal', dorsal)):
            refLoad = totalLoad(ref)
            sel = highLoad(refLoad)
            maps = []
            for p in order:
                maps.append(meanMap(p, sel))
            rowTitle = (name + ' high-load frames (top ' + str(100 - TOP_PCT) + '% of '
                        + name + ' load)')
            rows.append((rowTitle, maps))
        return [rows, colTitles, order]

    # Each pad over its own high-load frames
    maps = []
    for p in order:
        padLoad = totalLoad([p])
        sel = highLoad(padLoad)
        maps.append(meanMap(p, sel))
    rowTitle = "each pad's own high-load frames (top " + str(100 - TOP_PCT) + '% of its load)'
    return [[(rowTitle, maps)], colTitles, order]


def exportPressureMaps(pads, sport, movement, saveFolder, fileName, title, closeFig=False, dpi=200):
    """
    Draw and save the presentation-style pressure maps of one trial: shared
    colour scales, cleaned sensels, smoothed maps on foot and leg outlines.

    Parameters
    ----------
    pads : list
        pad dicts from makePad / padsFromTS
    sport : str
        sport, e.g. 'Cycling', 'Ski', 'WorkWear'. Picks the colour scale
        (Ski, Snowboard, Nordic and Cycling have their own; any other sport
        uses the footwear scales) and, for Snowboard and Cycling, the frames
    movement : str
        'static' or 'dynamic'
    saveFolder : str
        folder for the figure (created if missing)
    fileName : str
        name of the saved figure, e.g. 'S01 walk BOA.png'
    title : str
        figure title
    closeFig : bool
        close the figure after saving (False keeps it open for the data check)
    dpi : int
        resolution of the saved figure

    Returns
    -------
    fig : matplotlib figure
        the figure (closed if closeFig), or None if the trial has no pads

    """
    if len(pads) == 0:
        print('   No pressure pads to map: ' + fileName)
        return None
    [rows, colTitles, order] = fileMaps(pads, sport, movement)
    n = len(colTitles)
    rowH = 5.6          # figure height per row [in]
    # Matplotlib's default style, so font sizes set by the calling script
    # (plt.rc) do not crowd the colour bars
    with plt.style.context('default'):
        fig = plt.figure(figsize=(2.9 * n + 0.6, rowH * len(rows) + 0.9))
        subs = fig.subfigures(len(rows), 1)
        subs = np.atleast_1d(subs)
        for sub, (rowTitle, maps) in zip(subs, rows):
            sub.suptitle(rowTitle, x=0.02, ha='left', fontsize=10.5, color=MUTED)
            axes = sub.subplots(1, n)
            axes = np.atleast_1d(axes)
            for ax, p, m, colTitle in zip(axes, order, maps, colTitles):
                sc = scaleFor(p['kind'], movement, sport)
                if p['kind'] == 'dorsal':
                    # Same foot outline as the plantar maps; pad row 1 = ankle
                    plotDorsalOnFoot(ax, m, sc)
                elif p['kind'] == 'cuff':
                    # Lower leg; pad row 1 = knee
                    plotCuffOnLeg(ax, m, sc)
                else:
                    plotPressureMap(ax, m, sc)
                ax.set_title(colTitle, fontsize=11, color=INK, loc='left')
        fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha='left', y=1.0, va='bottom')
        fig.text(0.01, -0.01, 'grey insufficient | green optimal | amber-red excessive (shared scale, kPa). '
                 'Illustrative: smoothed, peaks lowered; use the statistics for values.',
                 fontsize=8, color=MUTED, va='top', wrap=True)
        if os.path.exists(saveFolder) == False:
            os.makedirs(saveFolder)
        fig.savefig(saveFolder + '/' + fileName, dpi=dpi, bbox_inches='tight')
    if closeFig:
        plt.close(fig)
    return fig
