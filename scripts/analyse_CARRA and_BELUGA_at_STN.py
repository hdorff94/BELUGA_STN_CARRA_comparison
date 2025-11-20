# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 17:43:30 2025

@author: u300737
"""
import glob
import os
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(1,os.getcwd()+"/plotting/")
sys.path.insert(2,os.getcwd()+"/src/analysing/")

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
import matplotlib
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import seaborn as sns


import metpy.calc as mpcalc
import metpy.constants as mpconsts
from metpy.units import units

#-----------------------------------------------------------------------------#
# Definitions
matplotlib.rcParams.update({"font.size":14})

# BELUGA class

class BELUGA():
    
    def __init__(self, main_path=os.getcwd()):
        self.station_name       = "Station Nord"        
        self.coordinates        = {"lat": 81.60,"lon": -16.65}
        self.main_path          = main_path
        self.flight_dates       = {
            "RF01":"20240324","RF02":"20240324","RF03":"20240325",
            "RF04":"20240325","RF05":"20240326","RF06":"20240326",
            "RF07":"20240327","RF08":"20240328","RF09":"20240328",
            "RF10":"20240329","RF11":"20240330","RF12":"20240401",
            "RF13":"20240401","RF14":"20240401","RF15":"20240402",
            "RF16":"20240402","RF17":"20240403","RF18":"20240404",
            "RF19":"20240404","RF20":"20240405","RF21":"20240406",
            "RF22":"20240407","RF23":"20240408","RF24":"20240408",
            "RF25":"20240409","RF26":"20240410","RF27":"20240411",
            "RF28":"20240412",
            #artificial merged dates
            "RF1312":"20240401","RF141312":"20240401"}
        self.temporary=True
    
    def open_met_data(self,rf="RF12"):
        self.flight=rf
        print(self.main_path)
        files=glob.glob(self.main_path+self.flight+"_*")
        if not len(files)==1:
            raise FileExistsError("either no or several files label with",
                                      rf, "exist!")
        else:
            balloon_df=pd.read_csv(files[0],index_col=0)
            self.opened_file=files[0]
            balloon_df.index=pd.DatetimeIndex(balloon_df.index)
            self.met_df=balloon_df
            return balloon_df
     
    def open_all_met_data(self,level="L1"):
         """
     
         Returns
         -------
         cpgn_met_df : pd.DataFrame
             Merged df containing met data from balloon for all RFs.

         """
         
         self.flights=self.flight_infos.index
         data_list=[]
         if level=="L1":
             for rf in self.flights:
                 try:
                     df=self.open_met_data(rf=rf)
                     print(rf," met data read")
                     data_list.append(df)
                 except: 
                     print("no met data for",rf,
                       " available, continue to next flight")
             # merge data
             cpgn_met_df=pd.concat(data_list)
             
         elif level=="L2":
             self.raw_data_path      = self.main_path +\
            "/BELUGA_TMP_met_probe/raw_data/"
             l2_path=self.raw_data_path+"/../temporary_data/"
             version_number="v2.2.nc"
             l2_files=glob.glob(l2_path+"*"+version_number)
             l2_ds=xr.open_mfdataset(l2_files, combine="nested",concat_dim="time")
             l2_df=l2_ds[["T","rh","z_b","vv"]].to_dataframe()
             l2_df.rename(columns={"T":"TEMP","rh":"RH","z_b":"ALT",
                                   "vv":"hor_vv"},inplace=True)
             cpgn_met_df=l2_df.copy()
         else:
             raise Exception("Wrong format given. Only L1 and L2 possible")
         return cpgn_met_df
     
    @staticmethod
    def calc_wspeed(df):
       df["hor_vv"]=np.sqrt(df["U_filtered"]**2+df["V_filtered"]**2)
       return df
   
    @staticmethod
    def calc_theta(df, temp_to_use="TEMP"):
       """
       This function calculates the potential temperature for the BELUGA
       temperature measurements

       Parameters
       ----------
       df : TYPE
           DESCRIPTION.
       temp_to_use : TYPE, optional
           DESCRIPTION. The default is "TEMP".

       Returns
       -------
       None.

       """
       
       df["Theta"]=np.nan
       # Prepare for metpy
       T_profile=df[temp_to_use]+273.15
       T_profile=T_profile * units.kelvin
       p_hPa=df["PRES"]
       p_hPa=p_hPa * units.hPa
       
       print("Calculate Potential Temperature")
       Theta_profile=mpcalc.potential_temperature(
           p_hPa.values * units.hPa,T_profile.values * units.kelvin)
       
       df["Theta"]=np.array(Theta_profile)
       return df
   
    @staticmethod
    def calc_theta_e(df,temp_to_use="TEMP"):
       """
        Calculates Equivalent potential temperature

        Parameters
        ----------
        df : TYPE
            DESCRIPTION.
        temp_to_use : TYPE, optional
            DESCRIPTION. The default is "TEMP".

        Returns
        -------
        df : TYPE
            DESCRIPTION.

    """ 
       df["Theta_e"]=np.nan
       # Prepare for metpy
       T_profile_temp=df[temp_to_use]+273.15
       T_profile=T_profile_temp.values * units.kelvin
       RH_profile  = df["RH"].values/100 #*units.percentage
       p_hPa=df["PRES"].values
       p_hPa=p_hPa * units.hPa
       print("Calculate Dewpoint")
       Td_profile=mpcalc.dewpoint_from_relative_humidity(T_profile,RH_profile)
       print("Calculate Equivalent Potential Temperature -- takes a while")
       Te_profile=mpcalc.equivalent_potential_temperature(p_hPa,
                                           T_profile,Td_profile)
       df["Theta_e"]=np.array(Te_profile)
       return df
   
    @staticmethod
    def calc_q_from_rh(df):
       """
       Specific humidity from relative humidity 
       
       Returns
       -------
       None.
           
       """
       print("Calculate q from RH")
       #Using metpy functions to calculate specific humidity from RH
       df["q"]     = np.nan 
       p_hPa=np.array(df["PRES"])
       p_hPa=p_hPa * units.hPa
       
   
       RH_profile=np.array(df["RH"])/100
       T_profile=np.array(df["TEMP"])+273.15
       T_profile=T_profile * units.kelvin
       
       mr_profile=mpcalc.mixing_ratio_from_relative_humidity(
           p_hPa,T_profile,RH_profile)
       q_profile=mpcalc.specific_humidity_from_mixing_ratio(mr_profile)
       df["q"]=np.array(q_profile.to('g/kg'))
       return df     
#%% CARRA class
class CARRA_cls():
    def __init__(self,main_path=os.getcwd(),carra_path=os.getcwd()+"/../"):  
        self.station_name       = "Station_Noord"
        self.coordinates        = STN_coords={"lat": 81.60,"lon": -16.65}
        self.main_path          = main_path
        self.name               = "CARRA"
        self.carra_path         = carra_path 
    def get_info(self):
        print("This is the reanalysis class for ",self.station_name,
              "gridded data from ",self.name)
    
    def open_STN_carra_period_heights(self):
        self.carra_STN_fname="STN_CARRA_height_levels_20240324_20240410.nc"
        self.carra_STN_ds=xr.open_dataset(self.carra_path+self.carra_STN_fname,
                                          engine="netcdf4")
    def open_sea_ice_2024(self,calc_mean_of_campaign=True):
        self.carra_seaice_fname=\
            "CARRA_west_sea_ice_STN_campaign_March_April_2024.nc"
        self.seaice_ds=xr.open_dataset(self.carra_path+self.carra_seaice_fname)
        if calc_mean_of_campaign:
            STN_period_seaice=self.seaice_ds.sel(
                valid_time=slice("2024-03-24","2024-04-11"))
            self.mean_seaice=STN_period_seaice.mean(dim="valid_time")
            return self.mean_seaice
        else:
            return None
        
    def calculate_carra_theta_e(self,var_to_use="self"):
        """
        Updated CARRA dataset with new variables Theta and Theta_e.

        Raises
        ------
        Exception
            raises exception if variables needed to calculate Theta_e,
            such as T or RH, are missing.

        """
        if isinstance(var_to_use, str):
            if var_to_use=="self":
                carra_var=self.carra_STN_ds
        else:
            carra_var=var_to_use
        
        if not [i in list(carra_var.keys()) for i in ["r","t"]]:
            raise Exception("Some variables are not included in the dataset.",
                            "Re-download the correct Reanalysis data")
        print("Start calculating the different temperatures")
        T_profile   = carra_var["t"]
        RH_profile  = carra_var["r"]
        p_hPa       = carra_var["pres"]
        if float(p_hPa.max())>10000:
            p_hPa       /= 100
        
        p_hPa=p_hPa * units.hPa
        
        print("Calculate Potential Temperature")
        Theta_profile=mpcalc.potential_temperature(p_hPa, T_profile)
        carra_var["theta"]=xr.DataArray(np.array(Theta_profile),
            coords=carra_var["t"].coords,attrs={'units': "K",
                'long_name':"Potential Temperature"})
        
        print("Calculate Dewpoint")
        Td_profile=mpcalc.dewpoint_from_relative_humidity(T_profile,
                                                          RH_profile)
        
        print("Calculate Equivalent Potential Temperature -- takes a while")
        Te_profile=mpcalc.equivalent_potential_temperature(p_hPa,
                                                           T_profile,
                                                           Td_profile)
        carra_var["theta_e"]=xr.DataArray(
            np.array(Te_profile),coords=carra_var["t"].coords,
            attrs={'units': "K",
                  'long_name':"Equivalent Potential Temperature"})
        
        print("Theta_e calculated")
        return carra_var   
        
    def calculate_carra_q_from_rh(self,var_to_use="self"):
        """
        
        
        Returns
        -------
        None.
            
        """
        print("Calculate q from RH")
        #Using metpy functions to calculate specific humidity from RH
        if isinstance(var_to_use, str):
            if var_to_use=="self":
                carra_var=self.carra_STN_ds
        else:
            carra_var=var_to_use
        
        p_hPa       = carra_var["pres"]
        p_hPa=p_hPa * units.hPa
        
    
        rh=carra_var["r"].data/100
        temperature=carra_var["t"].data * units.K
        
        mixing_ratio=mpcalc.mixing_ratio_from_relative_humidity(
            p_hPa,temperature,rh)
        q=mpcalc.specific_humidity_from_mixing_ratio(mixing_ratio)
        specific_humidity=xr.DataArray(
            np.array(q),
                dims=["valid_time","heightAboveGround"])
    
        carra_var=carra_var.assign({"specific_humidity":specific_humidity})
        return carra_var
    
    def calculate_carra_wspeed_and_wdir(self,var_to_use="self"):
        """
        Calculates wspeed and wdir from u and v component.

        """
        #Wind speed
        if isinstance(var_to_use,str):
            if var_to_use=="self":
                carra_var=self.carra_ds
        else:
            carra_var=var_to_use
            carra_var["wspeed"]=np.sqrt(carra_var["u"]**2+\
                                       carra_var["v"]**2)
        print("Wspeed calculated")
        # Wind direction
        print("wind direction not yet calculated. Tbd.")
        return carra_var
#%% Plotting
def verticalprofile_CARRA_for_specific_flight(STN_carra,data_df,rf="RF12",
                                              plot_flight=False,moisture="rh"):
    
    matplotlib.rcParams.update({"font.size":24})
    
    from matplotlib.lines import Line2D
    # Correct offset in different heights. BELUGA measures height above msl, 
    # whereas CARRA height is provided in height above ground level
    df=data_df.copy()
    ground_alt=30
    df["ALT"]-=ground_alt
    df.name=rf
    ylim=700
    if df["ALT"].max()<550:
        ylim=550
    yticks=np.arange(0,ylim+50,100)
    ##### Reassign data
    flight_date             = str(df.index[0].date())
    if not STN_carra=={}:
        carra_theta_df          = STN_carra["theta"]#.to_dataframe()
        carra_wspeed_df         = STN_carra["wspeed"]#.to_dataframe()
        carra_moisture_df       = STN_carra[moisture]#.to_dataframe()
        alt=np.array(carra_theta_df.columns)
        alt=alt[np.newaxis,:]
        alt_array=np.repeat(alt,carra_theta_df.shape[0],axis=0)
        
    if moisture=="rh":
        moisture_label = "RH"
        moisture_unit  = " (%)"
    elif moisture=="q":
        moisture_label = "q"
        moisture_unit  = " ($\mathrm{g\,kg}^{-1})$"
    
    quick_scatter=plt.figure(figsize=(16,12))
    if not plot_flight:
        gs = GridSpec(1, 3, figure=quick_scatter)    
        ax1=quick_scatter.add_subplot(gs[0])
        ax2=quick_scatter.add_subplot(gs[1])
        ax3=quick_scatter.add_subplot(gs[2])
        sub_fig_labels=["(a)","(b)","(c)"]
    else:
        import beluga_plotting
        gs = GridSpec(2, 3, figure=quick_scatter,
                      height_ratios=[0.35,1],wspace=.2)    
        ax0=quick_scatter.add_subplot(gs[0,:])
        beluga_plotting.plot_RF_height(df,ax_obj=ax0)      
        ax1=quick_scatter.add_subplot(gs[1,0])
        ax2=quick_scatter.add_subplot(gs[1,1])
        ax3=quick_scatter.add_subplot(gs[1,2])
        sub_fig_labels=["(b)","(c)","(d)"]
    # Create a proxy artist for the legend with a larger marker size
    legend_marker_size = 20  # Larger size for the legend
    beluga_lgd_handle = Line2D([0], [0], marker='o', color='salmon',
            markersize=legend_marker_size, label='BELUGA')
    carra_lgd_handle = Line2D([0], [0], marker='o', color='white',
            markersize=legend_marker_size, markeredgecolor="darkred",
            markeredgewidth=3,label='CARRA')
    # Create legend objects
    
    # Scatter plots
    ax1.scatter(df["Theta"],df["ALT"],color="salmon",s=1) # BELUGA
    if not STN_carra=={}:
        ax1.scatter(carra_theta_df.values,alt_array,color="w",s=50,
                edgecolor="darkred",lw=2) # CARRA
    
    
    ax1.set_yticks(yticks)
    ax1.set_xlim([int(df["Theta"].dropna().min())-2,
                  int(df["Theta"].loc[lambda v: v<np.Inf].max())+2])
    ax1.set_ylabel("Height AGL (m)")
    ax1.set_xlabel("$\Theta$ (K)")
    ax1.legend(handles=[beluga_lgd_handle],
           loc="center left",fontsize=16)

    if not STN_carra=={}:
        ax1.legend(handles=[beluga_lgd_handle,carra_lgd_handle],
               loc="center left",fontsize=16)
            
    #-------------------------------------------------------------------------#
    # Wind speed
    ax2.scatter(df["hor_vv"],df["ALT"],color="lightgreen",s=1)
    if not STN_carra=={}:
        ax2.scatter(carra_wspeed_df.values,alt_array,
                color="w",s=50,edgecolor="darkgreen",lw=2)
    
    ax2.set_yticks(yticks)
    ax2.set_xlim([int(df["hor_vv"].dropna().min())-2,
                  int(df["hor_vv"].loc[lambda v: v<np.Inf].max())+2])
    if df["hor_vv"].max()<7.5:
        ax2.set_xlim([0,7.5])
    else:
        ax2.set_xlim([0,10])
    ax2.set_xlabel("Wind speed ($\mathrm{m\,s}^{-1}$)")
    #-------------------------------------------------------------------------#
    # Relative humidity
    ax3.scatter(df[moisture_label],df["ALT"],color="lightblue",s=1)
    if not STN_carra=={}:
        ax3.scatter(carra_moisture_df.values,alt_array,
                color="w",s=50,edgecolor="darkblue",lw=2)
    
        
    ax1.set_ylim([0,ylim])
    ax2.set_ylim([0,ylim])
    ax3.set_ylim([0,ylim])
    ax3.set_yticks(yticks)
    if moisture=="rh":
        ax3.set_xlim([0,100])
    elif moisture=="q":
        ax3.set_xlim([0,2])
    ax3.set_xlabel(moisture_label+moisture_unit)
        
    for axis in ['bottom','left']:
        ax1.spines[axis].set_linewidth(2)
        ax2.spines[axis].set_linewidth(2)
        ax3.spines[axis].set_linewidth(2)
        ax1.yaxis.set_tick_params(width=2,length=6)
        ax1.xaxis.set_tick_params(width=2,length=6)
        ax2.yaxis.set_tick_params(width=2,length=6)
        ax2.xaxis.set_tick_params(width=2,length=6)
        ax3.yaxis.set_tick_params(width=2,length=6)
        ax3.xaxis.set_tick_params(width=2,length=6)
    
    ax1.text(0.03,0.95,sub_fig_labels[0],transform=ax1.transAxes,fontsize=20)
    ax2.text(0.03,0.95,sub_fig_labels[1],transform=ax2.transAxes,fontsize=20)
    ax3.text(0.03,0.95,sub_fig_labels[2],transform=ax3.transAxes,fontsize=20)
    
    plt.subplots_adjust(wspace=0.5,hspace=0.3)
    sns.despine(offset=10)
    plot_path=os.getcwd()+"/plots/"+rf+"/"
    os.makedirs(plot_path,exist_ok=True)
    major_name="Vertical_profiles_BELUGA_"
    if not STN_carra=={}:
        major_name+="CARRA_"
    fig_name=major_name+moisture_label+"_"+\
        rf+"_"+flight_date+".png"
    quick_scatter.savefig(plot_path+fig_name,dpi=300,bbox_inches="tight")
    print("Figure saved as:", plot_path+fig_name)
    
def plot_campaign_overview(carra_STN_dict,BELUGA_cls,moisture="RH",
                           include_theta_contours=False,theta_var="theta"):
    """
    This routine plots the CARRA data interpolated onto the STN location over 
    the period of the STN BELUGA measurement campaign by timeseries for 
    different meteorological quantities in a multipanel plot. 
    Illustrated are potential temperature for two levels as a proxy for 
    stability and near-surface wind speeds (a). Furthermore the RF categorised
    by defined ABL transition events are specified as vertical lines. 

    Parameters
    ----------
    carra_STN_dict : dict
        CARRA vertical data interpolated to STN location.
    BELUGA_cls : class
        BELUGA data class object for executing all functions of BELUGA.
    moisture : str, optional
        Moisture label to be plotted, this can be either relative humidity (RH)
        or specific humidity (q). The default is "RH".
    include_theta_contours : boolean, optional
        Switch for either line plot of selected theta heights (see manuscript)
        or contourplots of temperature variable as for RH and wind speed below.
        Default is False.
    
    theta_var: str, optional
        Variable name of temperature quantity to be selected if 
        include_theta_contours is True. Default is "theta".
    Returns
    -------
    None.

    """
    # Campaign overview 
    matplotlib.rcParams.update({"font.size":22})
    cmpgn_ts_plot=plt.figure(figsize=(16,12))
    ax1=cmpgn_ts_plot.add_subplot(311)
    ax1.spines['top'].set_visible(False)
    if not include_theta_contours:
        ax1.plot(carra_STN_dict["theta"][50], color="w",
             lw=3)
        ax1.plot(carra_STN_dict["theta"][500], color="w",
             ls="-",lw=3)

        ax1.plot(carra_STN_dict["theta"][50], color="darkred",
             label="$\Theta_{\mathrm{50\,m}}$",zorder=2)
        ax1.plot(carra_STN_dict["theta"][500], color="salmon",
             ls="-",label="$\Theta_{\mathrm{500\,m}}$",zorder=2)

        ax12=ax1.twinx()
        ax12.plot(carra_STN_dict["wspeed"][50],color="w",
                  ls="-",lw=3)
        ax12.plot(carra_STN_dict["wspeed"][50],color="grey",
                  ls="--",label="$WS_{50\,m}$",zorder=2)
        ax12.set_ylabel("Wind speed ($\mathrm{m\,s}^{-1}$)")
        ax12.set_ylim([0,10])
        try: 
            for f in BELUGA_cls.flight_infos.index:
                ax1.axvspan(pd.Timestamp(
                    BELUGA_cls.flight_infos["Start Time"].loc[f]),
                    pd.Timestamp(BELUGA_cls.flight_infos["End Time"].loc[f]),
                    facecolor="grey",alpha=.5)
                
            for l in range(BELUGA_cls.LLJ_flights.shape[0]):
                label=""
                if l==BELUGA_cls.LLJ_flights.shape[0]-1:
                    label="LLJ"
                index_val=BELUGA_cls.LLJ_flights.index[l]
                ax1.axvspan(
                    pd.Timestamp(BELUGA_cls.LLJ_flights["Start Time"].loc[index_val]),
                    pd.Timestamp(BELUGA_cls.LLJ_flights["End Time"].loc[index_val]),
                    facecolor='mediumseagreen',alpha=.5,label=label)
    
            for c in range(BELUGA_cls.cloud_flights.shape[0]):
                label=""
                if c==BELUGA_cls.cloud_flights.shape[0]-1:
                    label="clear$\leftrightarrow$cloudy"
                index_val=BELUGA_cls.cloud_flights.index[c]
                ax1.axvspan(
                    pd.Timestamp(BELUGA_cls.cloud_flights["Start Time"].loc[index_val]),
                    pd.Timestamp(BELUGA_cls.cloud_flights["End Time"].loc[index_val]),
                    alpha=0.5, facecolor='steelblue',
                    label=label)    
            
            for n in range(BELUGA_cls.night_flights.shape[0]):
                label=""
                if n==BELUGA_cls.night_flights.shape[0]-1:
                    label="day$\leftrightarrow$night"
                index_val=BELUGA_cls.night_flights.index[n]
                
                ax1.axvspan(pd.Timestamp(
                    BELUGA_cls.night_flights["Start Time"].loc[index_val]),
                    pd.Timestamp(BELUGA_cls.night_flights["End Time"].loc[index_val]),
                    alpha=0.5, facecolor='orange',label=label)
        except:
            pass

        ax1.spines['top'].set_visible(False)

        ax1.legend(ncol=6,fontsize=18,bbox_to_anchor=(0.04,1.02),
                   bbox_transform=ax1.transAxes)
        ax12.legend(loc="upper right",fontsize=16.5)
        ax12.spines['top'].set_visible(False)

        
        ax1.set_ylabel("$\Theta$ (K)")
        ax1.set_ylim([240,280])
    else:
        x,y=np.meshgrid(carra_STN_dict[theta_var].index,
                        carra_STN_dict[theta_var].columns)

        C0=ax1.contourf(x,y,carra_STN_dict[theta_var].T.values,
                        levels=np.linspace(240,270,31),cmap="Spectral_r",
                        extend="both")
        cax0 = cmpgn_ts_plot.add_axes([0.95, 0.65, 0.01, 0.2])
        cbar=plt.colorbar(C0, cax=cax0)
        cbar.set_label(theta_var+'(K)', labelpad=1)
        cbar.set_ticks([240,250,260,270])
        ax1.set_ylabel("Height AGL (m)")
        ax1.set_ylim([0,500])
        
    
    for axis in ['bottom','left']:
        ax1.spines[axis].set_linewidth(2)
    ax1.yaxis.set_tick_params(width=2,length=6)
    ax1.xaxis.set_tick_params(width=2,length=6)
    
    # x-axis
    ax1.set_xticks(["2024-03-24","2024-03-26","2024-03-28","2024-03-30",
                "2024-04-01","2024-04-03","2024-04-05","2024-04-07",
                "2024-04-09","2024-04-11"])
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
   
    ax1.set_xlim([pd.Timestamp("2024-03-24"),pd.Timestamp("2024-04-11")])
    #-----------------------------------------------------------------------------#
    ax2=cmpgn_ts_plot.add_subplot(312)
    x,y=np.meshgrid(carra_STN_dict["wspeed"].index,
                    carra_STN_dict["wspeed"].columns)

    C1=ax2.contourf(x,y,carra_STN_dict["wspeed"].T.values,vmin=0,vmax=15,
                    extend="max")
    cax1 = cmpgn_ts_plot.add_axes([0.95, 0.4, 0.01, 0.2])
    cbar=plt.colorbar(C1, cax=cax1)
    cbar.set_label('Wind speed ($\mathrm{m\,s}^{-1}$)', labelpad=1)
    cbar.set_ticks([0,5,10,15])
    ax2.set_ylabel("Height AGL (m)")
    ax2.set_ylim([0,500])
    ax2.set_xticks(["2024-03-24","2024-03-26","2024-03-28","2024-03-30",
                    "2024-04-01","2024-04-03","2024-04-05","2024-04-07",
                    "2024-04-09","2024-04-11"])
    
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.set_xlim([pd.Timestamp("2024-03-24"),pd.Timestamp("2024-04-11")])

    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    for axis in ['bottom','left']:
        ax2.spines[axis].set_linewidth(2)
    ax2.yaxis.set_tick_params(width=2,length=6)
    ax2.xaxis.set_tick_params(width=2,length=6)

    #-------------------------------------------------------------------------#
    if moisture=="rh":
        moisture_label = "RH"
        moisture_unit  = " (%)"
        moisture_cmap  = "Blues"
    elif moisture=="q":
        moisture_label = "q"
        moisture_unit  = " ($\mathrm{g\,kg}^{-1}$"
        moisture_cmap  = "Blues_r"
    ax3=cmpgn_ts_plot.add_subplot(313)
    C2=ax3.contourf(x,y,carra_STN_dict[moisture].T.values,cmap=moisture_cmap,
                    vmin=0,vmax=100,extend="max")
    cax2 = cmpgn_ts_plot.add_axes([0.95, 0.13, 0.01, 0.2])

    cbar2=plt.colorbar(C2, cax=cax2)
    cbar2.set_label(moisture_label+moisture_unit)
    cbar2.set_ticks([20,40,60,80,100])
    
    ax3.set_ylabel("Height AGL (m)")
    ax3.set_xticks(["2024-03-24","2024-03-26","2024-03-28","2024-03-30",
                    "2024-04-01","2024-04-03","2024-04-05","2024-04-07",
                    "2024-04-09","2024-04-11"])
    
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.set_ylim([0,500])
    ax3.set_xlim([pd.Timestamp("2024-03-24"),pd.Timestamp("2024-04-11")])
    for axis in ['bottom','left']:
        ax3.spines[axis].set_linewidth(2)
    ax3.yaxis.set_tick_params(width=2,length=6)
    ax3.xaxis.set_tick_params(width=2,length=6)
    ax3.set_xlabel("Date in 2024 (MM-DD)")
    # Make vertical ticks fixed
    ax2.set_yticks([0,250,500])
    ax3.set_yticks([0,250,500])
    ax1.text(0.01,0.9,"(a)",color="k",transform=ax1.transAxes,
             fontsize=16.5,bbox=dict(facecolor='whitesmoke',
                 edgecolor="black", boxstyle='round'))
    ax2.text(0.01,0.9,"(b)",color="k",transform=ax2.transAxes,
             fontsize=16.5,bbox=dict(facecolor='whitesmoke',
                       edgecolor="black", boxstyle='round'))
    ax3.text(0.01,0.9,"(c)",color="k",transform=ax3.transAxes,
             fontsize=16.5,bbox=dict(facecolor='whitesmoke',
                 edgecolor="black", boxstyle='round'))
    
    plt.subplots_adjust(wspace=0.4,hspace=0.4)

    fig_name="CARRA_STN_campaign_series.png"
    if include_theta_contours:
        fig_name=theta_var+"_"+fig_name
    plot_path=os.getcwd()+"/plots/campaign_overview/"
    os.makedirs(plot_path,exist_ok=True)

    cmpgn_ts_plot.savefig(plot_path+fig_name, dpi=600, bbox_inches="tight")
    print("Figure saved as:", plot_path+fig_name)

def synoptic_carra_map(CARRA_cls,carra_ds,main_path,
        dates=['2024-03-23', '2024-03-30', '2024-04-05', '2024-04-10'],
        theta_height=850,wind_height=1000):
    """
    This routine plots maps of Theta_e at 850 hPa for four specific days during
    the STN BELUGA measurement campaign in Spring 2024 as 2x2 multipanels,
    referring to the CARRA west domain data. Isolines of 500 hPa geopotential
    meters are superimposed. 

    Parameters
    ----------
    CARRA_cls : class
        class object of the CARRA reanalysis.
    carra_ds : xr.Dataset
        CARRA dataset for the campaign period.
    main_path : str
        main path to navigate towards plot data paths.
    theta_height : int, optional
        Pressure height to consider Theta_e from. The default is 850.
    wind_height : int, optional
        Pressure height to consider wind speed. The default is 1000.
        Note, currently wind data is not shown and neglected.

    Returns
    -------
    None.

    """
    import cartopy
    import cartopy.crs as ccrs
    import cartopy.io.img_tiles as cimgt
    # Define the list of dates
    
    if carra_ds==None:
        # Just get the grid region
        from scipy.spatial import ConvexHull
        #---------------------------------------------------------------------#
        #Collocation to Station Noord coordinates
        STN_coords={"lat": 81.60,
                "lon": -16.65}
    
        lon_lim=[-22,-14]
        lat_lim=[81,82.]
        # Open CARRA grid
        carra_grid_df=CARRA_cls.get_carra_grid()
        grid_points             = carra_grid_df.values
        # Step 1: Calculate the convex hull
        hull = ConvexHull(grid_points)

        # Step 2: Get the vertices of the convex hull for plotting
        hull_points = grid_points[hull.vertices]
        hull_edges=pd.DataFrame(data=np.nan,index=range(5),
                                columns=["lat","lon"])
        hull_edges["lat"].iloc[0:4]=hull_points[0:4, 0]
        hull_edges["lon"].iloc[0:4]=hull_points[0:4,1]
        hull_edges["lat"][4]=hull_edges["lat"].iloc[0]
        hull_edges["lon"][4]=hull_edges["lon"].iloc[0]
    #-------------------------------------------------------------------------#
    #Collocation to Station Noord coordinates
    STN_coords={"lat": 81.60,
                "lon": -16.65}
    x1=STN_coords["lon"]
    y1=STN_coords["lat"]
    STN_color="mediumorchid"
    # Lat/Lon
    lon_lim=[-20,-14]
    lat_lim=[81,82]
    central_lon=-30
    theta_levels=np.linspace(250,290,21)
    
    big_extent  =[-57,-7,50,89]
    stamen_terrain = StadiaStamen('terrain-background')
        
    # Prepare the figure and axes
    fig, axs = plt.subplots(2, 2, figsize=(16, 12),
                subplot_kw={"projection":\
                    ccrs.NorthPolarStereo(central_longitude=central_lon)})
        
    # Set common features for the plots
    panel_labels=["(a)","(b)","(c)","(d)"]
    
    for i, ax in enumerate(axs.flatten()):
        
        
        # Open CARRA data
        if dates==['2024-03-23', '2024-03-30', '2024-04-05', '2024-04-10']:
            is_additional=False
            # Define model data month
            if dates[i][5:7]=="03":
                carra_fname="CARRA_West_p_levels_00_12_March_2024.nc"
            else:
                carra_fname="CARRA_West_p_levels_00_12_April_2024.nc"
            
            carra_file=main_path+carra_fname
            carra=xr.open_dataset(carra_file)
            carra_ds=carra.sel({"valid_time":dates[i]+" 12:00"})
            carra_ds["pres"]=carra_ds["pressure_level"].copy()
            carra_ds=CARRA_cls.calculate_carra_theta_e(var_to_use=carra_ds)
            carra_ds=CARRA_cls.calculate_carra_wspeed_and_wdir(var_to_use=carra_ds)
            carra_ds["longitude"]=carra_ds["longitude"].where(
                carra_ds["longitude"]<180,carra_ds["longitude"]-360)
        else:
            is_additional=True
            theta_levels=np.linspace(260,300,21)
            
            import glob
            CARRA_path=os.getcwd()+"/../../CARRA_STN/"
            CARRA_fname="CARRA_west_STN*"
            CARRA_files=glob.glob(CARRA_path+CARRA_fname)
            carra_ds=xr.open_mfdataset(CARRA_files,combine="nested",
                           concat_dim="valid_time")
            carra_ds=carra_ds.sel({"valid_time":dates[i]+" 12:00"})
            
            carra_ds["pres"]=carra_ds["pressure_level"].copy()
            carra_ds=CARRA_cls.calculate_carra_theta_e(var_to_use=carra_ds)
            carra_ds=CARRA_cls.calculate_carra_wspeed_and_wdir(var_to_use=carra_ds)
            carra_ds["longitude"]=carra_ds["longitude"].where(
                carra_ds["longitude"]<180,carra_ds["longitude"]-360)

        theta_e  = carra_ds["theta_e"].sel({"pressure_level":theta_height})
        geopot = carra_ds["z"].sel({"pressure_level":500})
        
        # Plot map
        ax.coastlines(resolution="50m")
        ax.add_feature(cartopy.feature.BORDERS)
        ax.set_extent(big_extent, crs=ccrs.Geodetic())
        ax.add_image(stamen_terrain, 2) #5)
        ## Iterate over the dates to create the subpanels
        # Extract data and Plotting theta
        lat_1d=np.array(carra_ds.latitude).flatten()
        lon_1d=np.array(carra_ds.longitude).flatten()
        
        #Plot Theta e
        theta_1d=np.array(theta_e.values).flatten()
        C1 = ax.scatter(lon_1d, lat_1d, c=theta_1d,vmin=theta_levels[0],
            vmax=theta_levels[-1],cmap="Spectral_r",s=2,
            transform=ccrs.PlateCarree())
        
        
        if i == 0:
            ax.text(x1-25, y1 - 2, "STN",
            fontsize=14,transform=ccrs.PlateCarree(),color=STN_color,
            ha="center",bbox=dict(facecolor='whitesmoke',edgecolor="black",
                                  boxstyle='round',alpha=0.6))
        
        ax.plot(x1, y1, '*',color=STN_color, markersize=20,markeredgecolor="k",
             transform=ccrs.PlateCarree(),zorder=20)
        
        ax.text(0.05,0.91,panel_labels[i],color="k",fontsize=20,
                     transform=ax.transAxes,zorder=30,
                     bbox=dict(facecolor='whitesmoke',edgecolor="black",
                                           boxstyle='round',alpha=.6))
        
        ax.text(0.25,0.04,dates[i],fontsize=20,transform=ax.transAxes,
                zorder=30,bbox=dict(facecolor="whitesmoke",edgecolor="black",
                                    boxstyle="round"))
        
        if not carra_ds:
            ax.plot([hull_edges["lon"][0],hull_edges["lon"][1]],
                      [hull_edges["lat"][0],hull_edges["lat"][1]],
                     color='coral', marker="s",markersize=10, 
                     markeredgecolor="k",linestyle="--", lw=4,
                     transform=ccrs.Geodetic())
            ax.plot([hull_edges["lon"][1],hull_edges["lon"][2]],
                      [hull_edges["lat"][1],hull_edges["lat"][2]],
                     color='coral', marker="s",markeredgecolor="k",
                     markersize=10, linestyle="--", lw=4,
                     transform=ccrs.Geodetic())
            ax.plot([hull_edges["lon"][1],hull_edges["lon"][2]],
                      [hull_edges["lat"][1],hull_edges["lat"][2]],
                     color='coral', marker="s",markersize=10,
                     markeredgecolor="k",mew=2,linestyle="--",
                     lw=4,transform=ccrs.Geodetic())
            ax.plot([hull_edges["lon"][2],hull_edges["lon"][3]],
                      [hull_edges["lat"][2],hull_edges["lat"][3]],
                     color='coral', marker="s",markersize=10, 
                     markeredgecolor="k",mew=2,linestyle="--",
                     lw=4,transform=ccrs.Geodetic())
            ax.plot([hull_edges["lon"][3],hull_edges["lon"][4]],
                      [hull_edges["lat"][3],hull_edges["lat"][4]],
                     color='coral', marker="s",markersize=10,
                     markeredgecolor="k",mew=2,linestyle="--",
                     lw=4,transform=ccrs.Geodetic())
        
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, 
                              x_inline=False, y_inline=False)
        
        if i==0:    
            gl.bottom_labels = False
            gl.top_labels    = True
            gl.right_labels  = False
        if i==1:
            gl.bottom_labels = False
            gl.top_labels    = True
            gl.right_labels  = True
            gl.left_labels   = False
        if i==2:
            gl.bottom_labels = True
            gl.top_labels    = False
            gl.right_labels  = False
            gl.left_labels   = True            
        if i==3:
            gl.bottom_labels = True
            gl.top_labels    = False
            gl.right_labels  = True
            gl.left_labels   = False
        
        gl.xlabel_style = {'size': 18}
        gl.ylabel_style = {'size': 18}
        gl.xlocator= mticker.FixedLocator([-100,-90,-80,-70,-60,-50,
                                           -40,-30,-20,-10,0,10,20,30])
        gl.ylocator = mticker.FixedLocator([55, 60,65,70,75,80])
    
        # Plotting isolines Geopot gpdm
        z_levels=np.linspace(4800, 5600, 17)
        lon=carra_ds["longitude"].values
        lat=carra_ds["latitude"].values
        z=geopot.values/10
        Cs=ax.contour(lon, lat,z,levels=z_levels,linestyles="--",
            colors='k', linewidths=1.5,transform=ccrs.PlateCarree())
        ax.clabel(Cs,z_levels[::2], fmt='%04d', fontsize=12,
                   inline=True,colors="k")
    
        # To be included for wind field illustration by quiver plots
        #    lon_step=2
        #    lat_step=1
        #    quiver_lon=np.array(era5_u["longitude"][::lon_step])
        #    quiver_lat=np.array(era5_u["latitude"][:])
        #    u=np.array(era5_u[12,:,::lon_step])
        #    v=np.array(era5_v[12,:,::lon_step])
            
        #    quiver=ax.quiver(quiver_lon,quiver_lat,
        #                      u,v,color="mintcream",
        #                      edgecolor="k",lw=1,
        #                      scale=8,scale_units="inches",
        #                      pivot="mid",width=0.02,zorder=20,
        #                      transform=ccrs.PlateCarree())
        # Add a color bar for theta
        
    cbar_ax = fig.add_axes([0.4, 0.02, 0.25, 0.02])
    cbar=fig.colorbar(C1, cax=cbar_ax,orientation="horizontal",
                      extend="both")
    cbar_ticks=[250,260,270,280,290]
    if is_additional:
        cbar_ticks=[260,270,280,290,300]
    cbar.set_ticks(cbar_ticks)
    cbar.ax.tick_params(labelsize=18)
    cbar_ax.set_xlabel("$\Theta_{e,\mathrm{"+str(theta_height)+\
                       "hPa}}$ (K)",fontsize=18)
    
    plt.subplots_adjust(wspace=-0.45,hspace=.04)
    #######################################################################
    fig_name="fig10_CARRA_theta_"+str(theta_height)+"hPa_region_wind_"+\
                    str(wind_height)+"hPa_campaign_overview"
    plot_path=main_path+"/plots/campaign_overview/"
    os.path.exists(plot_path,exist_ok=True)
    file_end=".png"
    fig_name+=file_end
    fig.savefig(plot_path+fig_name,dpi=300,bbox_inches="tight")
    print("Figure saved as:", plot_path+fig_name)
#-----------------------------------------------------------------------------#
#%% MAIN
def main():
    # Switches for data sources to plot
    do_campaign_carra_overview = True # campaign period CARRA pressure-level data 
                                      # required from (Schyberg et al, 2021:
                                      # https://doi.org/10.24381/cds.8679900d)
    compare_carra_beluga = True       # uses given STN location selection data 
                                   #-----------------------------------------------------------------------------#
    STN_coords={"lat": 81.60,
            "lon": -16.65}
    #-----------------------------------------------------------------------------#
    # Flight definitions
    flight_list={"RF12":"20240401",
                 "RF13":"20240401",
                 "RF14":"20240401",
                 "RF1312":"20240401",
                 "RF141312":"20240401",
                 }
    flight="RF12"
    # define the path where your BELUGA data can be accessed
    main_path=os.getcwd()+"/BELUGA_data/"
    
    #-----------------------------------------------------------------------------#
    # Open and allocate classes
    BELUGA_cls=BELUGA(main_path=main_path)
    #BELUGA_cls.get_flight_information()
    
    if not do_campaign_carra_overview:
        # Open Beluga data and compare with CARRA
        if not flight=="RF141312":
            df=BELUGA_cls.open_met_data(rf=flight)
        elif flight=="RF141312": # combine flights of flight day 1 April 2024
            df_rf12=BELUGA_cls.open_met_data(rf="RF12")
            df_rf13=BELUGA_cls.open_met_data(rf="RF13")
            df_rf14=BELUGA_cls.open_met_data(rf="RF14")
            df=pd.concat([df_rf12,df_rf13,df_rf14])
            
            df["TEMP"][df["TEMP"]>0]=np.nan
        
            # Calculate Auxiliary meteorological quantities
            df = BELUGA_cls.calc_wspeed(df)
            df = BELUGA_cls.calc_theta(df)
            df = BELUGA_cls.calc_theta_e(df)
            df = BELUGA_cls.calc_q_from_rh(df)
       
        # Calculate Auxiliary meteorological quantities
        df = BELUGA_cls.calc_wspeed(df)
        df = BELUGA_cls.calc_theta(df)
        df = BELUGA_cls.calc_theta_e(df)
        df = BELUGA_cls.calc_q_from_rh(df)
            
        # single specific day
        if not flight=="RF1312" and not flight=="RF141312":
            start_hour = BELUGA_cls.flight_infos["Start Time"][flight].hour
            end_hour   = BELUGA_cls.flight_infos["End Time"][flight].hour+2 # for correct indexing
        elif flight=="RF1312":
            start_hour                = BELUGA_cls.flight_infos.loc["RF12"][\
                                            "Start Time"].hour
            end_hour                  = BELUGA_cls.flight_infos.loc["RF13"][\
                                            "End Time"].hour+2
        elif flight=="RF141312":
            start_hour                = BELUGA_cls.flight_infos.loc["RF12"][\
                                            "Start Time"].hour
            end_hour                  = BELUGA_cls.flight_infos.loc["RF14"][\
                                            "End Time"].hour+2
    #%% All campaign measurements
    
    #%% CARRA plotting
    moisture_var="rh"
    # Open CARRA height level data for campaign period
    CARRA=CARRA_cls()
    CARRA.get_info()
    CARRA.open_STN_carra_period_heights()
    carra_ds=CARRA.carra_STN_ds
    carra_ds=carra_ds.sortby("valid_time")
    #CARRA.cut_carra_to_beluga_rf(start_hour,end_hour)
    if not do_campaign_carra_overview:
        
        if not flight=="RF1312" and not flight=="RF141312" and not flight=="RF1516":
            times=BELUGA_cls.flight_infos.loc[flight]
            
            carra_start_time                = times["Start Time"].round("60min")-\
                                            pd.Timedelta("60min")
            carra_end_time                  = times["End Time"].round("60min")+\
                                            pd.Timedelta("60min")
        elif flight=="RF1312":
            carra_start_time                = BELUGA_cls.flight_infos.loc["RF12"][\
                                                "Start Time"].round("60min")-\
                                                pd.Timedelta("60min")
            carra_end_time                  = BELUGA_cls.flight_infos.loc["RF13"][\
                                                "End Time"].round("60min")+\
                                                pd.Timedelta("60min")
        elif flight=="RF141312":
            carra_start_time                = BELUGA_cls.flight_infos.loc["RF12"][\
                                                "Start Time"].round("60min")-\
                                                pd.Timedelta("60min")
                                                
            carra_end_time                  = BELUGA_cls.flight_infos.loc["RF14"][\
                                                "End Time"].round("60min")+\
                                                pd.Timedelta("60min")
            cutted_carra_rf_ds              = carra_ds.sel(valid_time=\
                                            slice(carra_start_time,carra_end_time))
            cutted_carra_rf_ds              = CARRA.calculate_carra_theta_e(
                                            var_to_use=cutted_carra_rf_ds)
            cutted_carra_rf_ds              = CARRA.calculate_carra_q_from_rh(
                                            var_to_use=cutted_carra_rf_ds)
        
        # Dictionary of relevant STN collocated data variables
        STN_CARRA_rf_dict               = {}
        STN_CARRA_rf_dict["theta"]      = pd.DataFrame(
            data=np.array(cutted_carra_rf_ds["theta"].values[:]),
            index=pd.DatetimeIndex(cutted_carra_rf_ds.valid_time[:]),
            columns=np.array(cutted_carra_rf_ds.heightAboveGround[:]))
        
        STN_CARRA_rf_dict["theta_e"]    = pd.DataFrame(
            data=np.array(cutted_carra_rf_ds["theta_e"].values[:]),
            index=pd.DatetimeIndex(cutted_carra_rf_ds.valid_time[:]),
            columns=np.array(cutted_carra_rf_ds.heightAboveGround[:]))
        
        STN_CARRA_rf_dict["rh"]         = pd.DataFrame(
            data=np.array(cutted_carra_rf_ds["r"].values[:]),
            index=pd.DatetimeIndex(cutted_carra_rf_ds.valid_time[:]),
            columns=np.array(cutted_carra_rf_ds.heightAboveGround[:]))
        
        STN_CARRA_rf_dict["wspeed"]     = pd.DataFrame(
            data=np.array(cutted_carra_rf_ds["ws"].values[:]),
            index=pd.DatetimeIndex(cutted_carra_rf_ds.valid_time[:]),
            columns=np.array(cutted_carra_rf_ds.heightAboveGround[:]))
       
        STN_CARRA_rf_dict["q"]          = pd.DataFrame(
            data=np.array(cutted_carra_rf_ds["specific_humidity"].values[:])*1000,
            index=pd.DatetimeIndex(cutted_carra_rf_ds.valid_time[:]),
            columns=np.array(cutted_carra_rf_ds.heightAboveGround[:]))
        
        STN_CARRA_rf_dict["pressure"]   = pd.DataFrame(
                            data=np.array(cutted_carra_rf_ds["pres"])) 
        #---------------------------------------------------------------------#
        # Plot vertical profiles for RF
        # Just plot BELUGA df
        verticalprofile_CARRA_for_specific_flight(
                {},df,rf=flight,moisture="q",
                plot_flight=True)
        # BELUGA CARRA for specific humidity q and relative humidity 
        verticalprofile_CARRA_for_specific_flight(
            STN_CARRA_rf_dict,df,rf=flight,moisture="q",plot_flight=True)
        verticalprofile_CARRA_for_specific_flight(
            STN_CARRA_rf_dict,df,rf=flight,moisture="rh",plot_flight=True)
    
    elif do_campaign_carra_overview:
        #entire campaign times
        print("Calculate entire Theta values. Takes a while")
        carra_ds=CARRA.calculate_carra_theta_e(var_to_use=carra_ds)
        carra_ds=CARRA.calculate_carra_q_from_rh(var_to_use=carra_ds)
        STN_CARRA_period_dict               = {}
        STN_CARRA_period_dict["theta"]      = pd.DataFrame(
                            data=np.array(carra_ds["theta"].values[:]),
                            index=pd.DatetimeIndex(carra_ds.valid_time[:]),
                            columns=np.array(carra_ds.heightAboveGround[:]))
        
        STN_CARRA_period_dict["theta_e"]    = pd.DataFrame(
                            data=np.array(carra_ds["theta_e"].values[:]),
                            index=pd.DatetimeIndex(carra_ds.valid_time[:]),
                            columns=np.array(carra_ds.heightAboveGround[:]))
        
        STN_CARRA_period_dict["rh"]          = pd.DataFrame(
                            data=np.array(carra_ds["r"].values[:]),
                            index=pd.DatetimeIndex(carra_ds.valid_time[:]),
                            columns=np.array(carra_ds.heightAboveGround[:]))
        
        STN_CARRA_period_dict["q"]          = pd.DataFrame(
                            data=np.array(carra_ds["specific_humidity"].values[:]),
                            index=pd.DatetimeIndex(carra_ds.valid_time[:]),
                            columns=np.array(carra_ds.heightAboveGround[:]))
        
        STN_CARRA_period_dict["wspeed"]     = pd.DataFrame(
                            data=np.array(carra_ds["ws"].values[:]),
                            index=pd.DatetimeIndex(carra_ds.valid_time[:]),
                            columns=np.array(carra_ds.heightAboveGround[:]))
        
        STN_CARRA_period_dict["pressure"]   = pd.DataFrame(
                            data=np.array(carra_ds["pres"])) 
        # Plotting
        # synoptic carra map
        #synoptic_carra_map(CARRA,None,main_path)
        # Timeseries of CARRA data at STN
        plot_campaign_overview(STN_CARRA_period_dict,
            BELUGA_cls,moisture="rh")
        plot_campaign_overview(STN_CARRA_period_dict,
                    BELUGA_cls,moisture="rh",include_theta_contours=True)
        plot_campaign_overview(STN_CARRA_period_dict,
            BELUGA_cls,moisture="rh",theta_var="theta_e",
            include_theta_contours=True)
    return None

if __name__ == '__main__':
    main()
    
