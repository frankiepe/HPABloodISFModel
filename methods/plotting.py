import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import methods.data_processing as dp
from scipy import stats
from methods import PARAMETER_BOUNDARIES as pb
import pandas as pd
import numpy as np
import os
from . import day_len, model_dict

def plot_model_output(m_n, res, times, crh_drive, outdir='model_output', filename='model_output', days_to_keep=1, plot_data=False, d_n=1):
    if m_n == '1':
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        axes = [ax1, ax2]
        ax1.plot(times, res.T[1], label='Cortisol', color='blue')
        ax2.plot(times, res.T[0], label='ACTH', color='orange')
        ax1.set_title('Cortisol in Blood Plasma')
        ax2.set_title('ACTH in Blood Plasma')
        ax1.set_ylabel('nmol/L')
        ax2.set_ylabel('pmol/L')
        ax2.set_xlabel('Time (minutes)')
    elif m_n == '2':
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
        axes = [ax1, ax2, ax3]
        ax1.plot(times, res.T[1], label='Cortisol', color='blue')
        ax2.plot(times, res.T[2], label='Cortisone', color='red')
        ax3.plot(times, res.T[0], label='ACTH', color='orange')
        ax1.set_title('Cortisol in Blood Plasma')
        ax2.set_title('Cortisone in Blood Plasma')
        ax3.set_title('ACTH in Blood Plasma')
        ax1.set_ylabel('nmol/L')
        ax2.set_ylabel('nmol/L')
        ax3.set_ylabel('pmol/L')
        ax3.set_xlabel('Time (minutes)')
    elif m_n in ['3a', '3b']:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
        axes = [ax1, ax2, ax3]
        if m_n == '3a':
            F_tot = res.T[1]+res.T[3]
            E_tot = res.T[2]+res.T[4]
        elif m_n == '3b':
            F_tot = res.T[1]+res.T[3]+res.T[4]
            E_tot = res.T[2]+res.T[5]+res.T[6]
        ax1.plot(times, F_tot, label='Total Cortisol', color='blue')
        ax1.plot(times, res.T[1], label='Free Cortisol', color='green')
        ax2.plot(times, E_tot, label='Total Cortisone', color='red')
        ax2.plot(times, res.T[2], label='Free Cortisone', color='yellow')
        ax3.plot(times, res.T[0], label='ACTH', color='orange')
        ax1.set_title('Cortisol in Blood Plasma')
        ax2.set_title('Cortisone in Blood Plasma')
        ax3.set_title('ACTH in Blood Plasma')
    else:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 8))
        F_tot = res.T[1]+res.T[3]
        E_tot = res.T[2]+res.T[4]
        ax1.plot(times, F_tot, label='Total Cortisol', color='#E83151')
        ax5 = ax1.twinx()
        ax5.yaxis.tick_left()
        ax5.yaxis.set_label_position("left")
        ax1.spines['left'].set_position(('axes', -0.095))
        ax5.plot(times, res.T[1], label='Free Cortisol', color='#E83151', alpha=0.6, linestyle='--')
        ax2.plot(times, E_tot, label='Total Cortisone', color='#6461A0')
        ax6 = ax2.twinx()
        ax6.yaxis.tick_left()
        ax6.yaxis.set_label_position("left")
        ax2.spines['left'].set_position(('axes', -0.095))
        ax6.plot(times, res.T[2], label='Free Cortisone', color='#6461A0', alpha=0.6, linestyle='--')
        ax3.plot(times, res.T[5], label='Free Cortisol', color='#E83151', alpha=0.8)
        ax3.plot(times, res.T[6], label='Free Cortisone', color='#6461A0', alpha=0.8)
        ax4.plot(times, res.T[0], label='ACTH', color='#FB8B24')
        ax1.set_ylabel('nmol/L (total)')
        ax2.set_ylabel('nmol/L (total)')
        ax5.set_ylabel('nmol/L (free)')
        ax6.set_ylabel('nmol/L (free)')
        ax3.set_ylabel('nmol/L')
        ax4.set_ylabel('pmol/L')
        ax3.set_xlabel('Time (minutes)')
        ax4.set_xlabel('Time (minutes)')
        ax1.set_title('Cortisol in Blood Plasma')
        ax2.set_title('Cortisone in Blood Plasma')
        ax3.set_title('Cortisol and Cortisone in ISF')
        ax4.set_title('ACTH in Blood Plasma')
        axes = [ax1, ax2, ax3, ax4, ax5, ax6]

    if plot_data:
        print(f"Plotting data for individual #{d_n}...")
        timesISF, timesBP, CORT, Cortisone, ACTH, mCORT, mCortisone = dp.get_data(d_n)
        sBP = pd.to_datetime(pd.Series(timesBP))
        startBP = ((sBP - sBP.iloc[0].floor('D')).dt.total_seconds()[0] / 60)
        sISF = pd.to_datetime(pd.Series(timesISF))
        startISF = ((sISF - sISF.iloc[0].floor('D')).dt.total_seconds()[0] / 60)
        timesBP = (sBP - sBP.iloc[0]).dt.total_seconds() / 60
        timesISF = (sISF - sISF.iloc[0]).dt.total_seconds() / 60
    
        # Align BP and ISF datasets
        if startBP < startISF:
            timesISF = timesISF+startISF-startBP
        elif startISF < startBP:
            timesBP = timesBP+startBP-startISF

        if m_n in ['1','2']:
            ax1.plot(timesBP, CORT, label='Cortisol data', color='blue', marker='o')
            if m_n == '1':
                ax2.plot(timesBP, ACTH, label='ACTH data', color='orange', marker='o')
            elif m_n == '2':
                ax2.plot(timesBP, Cortisone, label='Cortisone data', color='red', marker='o')
                ax3.plot(timesBP, ACTH, label='ACTH data', color='orange', marker='o')
        elif m_n in ['3a','3b','4','5','6']:
            ax1.plot(timesBP, CORT, label='Total Cortisol data', color='#E83151', marker='o')
            if m_n in ['3a','3b']:
                ax2.plot(timesBP, Cortisone, label='Total Cortisone data', color='red', marker='o')
                ax3.plot(timesBP, ACTH, label='ACTH data', color='orange', marker='o')
            elif m_n in ['4', '5', '6']:
                ax2.plot(timesBP, Cortisone, label='Total Cortisone data', color='#6461A0', marker='o')
                ax3.plot(timesISF, mCORT, label='Free Cortisol data', color='#E83151', marker='o', alpha=0.8)
                ax3.plot(timesISF, mCortisone, label='Free Cortisone data', color='#6461A0', marker='o', alpha=0.8)
                ax4.plot(timesBP, ACTH, label='ACTH data', color='#FB8B24', marker='o')

    for ax in axes:
        ax.set_xlim(list(times)[0], list(times)[-1])
        for i in range(days_to_keep):
            ax.axvline(x=day_len*i, color='gray', linestyle='--') 
        if ax in [ax5,ax6]:
            ax.legend(loc='upper left', bbox_to_anchor=(0.25, 1))
        else:
            ax.legend(loc='upper left', bbox_to_anchor=(0, 1))
        axn = ax.twinx()
        axn.plot(times, crh_drive, color = 'grey', alpha = 0.4)
        axn.set_ylabel('CRH drive', color = 'grey')

    plt.suptitle('Corticosteroid and ACTH Levels Over Time')

    savedir = f'output/' + outdir + f"/{model_dict[m_n]}/plots"
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    fig.tight_layout()
    plt.savefig(f'{savedir}/{filename}.png')
    plt.close(fig)

def plot_parameter_histograms(param_values, param_name, hist_file, thresh, model, bins=20, plot_best_fit=False, df=None):
    lb = pb[model][param_name][0]
    ub = pb[model][param_name][1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(1/(ub-lb), color = 'black', alpha = 0.5)
    kde = stats.gaussian_kde(param_values)
    xr = np.linspace(lb, ub, 1000)
    ax.plot(xr, kde(xr), color = 'black', alpha = 0.5)
    ax.set_title(f"Histogram of accepted values for parameter '{param_name}' (threshold={thresh})")
    ax.set_xlabel(param_name)
    ax.set_ylabel('Density')
    ax.set_xlim(lb, ub)
    ax.fill_between(xr, 0, 1/(ub-lb), color='tab:blue', alpha=0.4, label='Prior dist.')
    ax.axvline(0.5*(ub-lb)+lb, color='tab:blue', alpha = 0.4, linestyle='--', label='Prior mean/median')
    if param_name in ['k_Fon', 'k_Eon', 'gamma_f_i', 'gamma_e_i']:
        _, bins, _ = ax.hist(param_values, bins=bins, density=True, color="grey", alpha=0.0001)
        logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
        ax.hist(param_values, bins=logbins, edgecolor='black', density=True, color="grey", alpha=0.1, label='Histogram', log=True)
        ax.set_xscale('log')
    else:
        ax.hist(param_values, bins=bins, edgecolor='black', density=True, color="grey", alpha=0.1, label='Histogram')
    ax.fill_between(xr, 0, kde(xr), color='tab:orange', alpha=0.4, label='Posterior')
    ax.axvline(np.mean(param_values), color='tab:orange', alpha = 0.4, linestyle='--', label='Posterior mean')
    ax.axvline(np.median(param_values), color='tab:orange', alpha = 0.4, linestyle='-.', label='Posterior median')
    ax.axvline(np.max(param_values), color='tab:red', alpha = 0.4, linestyle='--', label='Max accept')
    ax.axvline(np.min(param_values), color='tab:red', alpha = 0.4, linestyle='-.', label='Min accept')
    if plot_best_fit and df is not None:
        i = 0
        for best_fit in df[param_name]:
            if i == 0:
                ax.axvline(best_fit, color='tab:green', alpha = 0.8, linestyle=':', label='Best fits')
                i+=1
            else:
                ax.axvline(best_fit, color='tab:green', alpha = 0.4, linestyle=':')
    print(f"Mean of accepted values for parameter '{param_name}': {np.mean(param_values)}")
    print(f"Median of accepted values for parameter '{param_name}': {np.median(param_values)}")
    print(f"Min of accepted values for parameter '{param_name}': {min(param_values)}")
    print(f"Max of accepted values for parameter '{param_name}': {max(param_values)}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(hist_file)
    plt.close(fig)

def plot_model_trajectories_ABC(dde_model, times, pars_accept, pars_reject, m_n, d_n, m_traj_file, days_to_keep=1, plot_rejected=False):

    # Load data
    timesISF, timesBP, CORT, Cortisone, ACTH, mCORT, mCortisone = dp.get_data(d_n)
    sBP = pd.to_datetime(pd.Series(timesBP))
    startBP = ((sBP - sBP.iloc[0].floor('D')).dt.total_seconds()[0] / 60)
    sISF = pd.to_datetime(pd.Series(timesISF))
    startISF = ((sISF - sISF.iloc[0].floor('D')).dt.total_seconds()[0] / 60)
    timesBP = (sBP - sBP.iloc[0]).dt.total_seconds() / 60
    timesISF = (sISF - sISF.iloc[0]).dt.total_seconds() / 60

    # Align BP and ISF datasets
    if startBP < startISF:
        timesISF = timesISF+startISF-startBP
    elif startISF < startBP:
        timesBP = timesBP+startBP-startISF

    data_max_time = timesISF[np.argmax(mCORT)]

    if m_n in ['1', '2', '3a', '3b']:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        axes = [ax1, ax2]
        if m_n == '1':
            if plot_rejected:
                for par_i in pars_reject:
                    res = dde_model.simulate(list(par_i), times, fitting=False, reject=False)
                    ax1.plot(times, res.T[1], color='grey', alpha=0.05)
                    ax2.plot(times, res.T[0], color='grey', alpha=0.05)
            n = 0
            for par_i in pars_accept:
                res = dde_model.simulate(list(par_i), times, fitting=False, reject=False)
                if n == 0:
                    ax1.plot(times, res.T[1], label='Cortisol', color='blue', alpha=0.1)
                    ax2.plot(times, res.T[0], label='ACTH', color='orange', alpha=0.1)
                    n+=1
                else:
                    ax1.plot(times, res.T[1], color='blue', alpha=0.1)
                    ax2.plot(times, res.T[0], color='orange', alpha=0.1)
            ax1.set_title('Cortisol in Blood Plasma')
        elif m_n == '2':
            if plot_rejected:
                for par_i in pars_reject:
                    res = dde_model.simulate(list(par_i), times, fitting=False, reject=False)
                    ax1.plot(times, res.T[1], color='grey', alpha=0.05)
                    ax1.plot(times, res.T[2], color='grey', alpha=0.05, linestyle = '--')
                    ax2.plot(times, res.T[0], color='grey', alpha=0.05)
            n = 0
            for par_i in pars_accept:
                res = dde_model.simulate(list(par_i), times, fitting=False, reject=False)
                if n == 0:
                    ax1.plot(times, res.T[1], label='Cortisol', color='blue', alpha=0.1)
                    ax1.plot(times, res.T[2], label='Cortisone', color='red', alpha=0.1)
                    ax2.plot(times, res.T[0], label='ACTH', color='orange', alpha=0.1)
                    n+=1
                else:
                    ax1.plot(times, res.T[1], color='blue', alpha=0.1)
                    ax1.plot(times, res.T[2], color='red', alpha=0.1)
                    ax2.plot(times, res.T[0], color='orange', alpha=0.1)
            ax1.set_title('Cortisol and Cortisone in Blood Plasma')
        else:
            if plot_rejected:
                for par_i in pars_reject:
                    res = dde_model.simulate(list(par_i), times, fitting=False, reject=False)
                    if m_n == '3a':
                        F_tot = res.T[1]+res.T[3]
                        E_tot = res.T[2]+res.T[4]
                    elif m_n == '3b':
                        F_tot = res.T[1]+res.T[3]+res.T[4]
                        E_tot = res.T[2]+res.T[5]+res.T[6]
                    ax1.plot(times, F_tot, color='grey', alpha=0.05)
                    ax1.plot(times, res.T[1], color='grey', alpha=0.05)
                    ax1.plot(times, E_tot, color='grey', alpha=0.05, linestyle = '--')
                    ax1.plot(times, res.T[2], color='grey', alpha=0.05, linestyle = '--')
                    ax2.plot(times, res.T[0], color='grey', alpha=0.05)
            n = 0
            for par_i in pars_accept:
                res = dde_model.simulate(list(par_i), times, fitting=False, reject=False)
                if m_n == '3a':
                    F_tot = res.T[1]+res.T[3]
                    E_tot = res.T[2]+res.T[4]
                elif m_n == '3b':
                    F_tot = res.T[1]+res.T[3]+res.T[4]
                    E_tot = res.T[2]+res.T[5]+res.T[6]
                if n == 0:
                    ax1.plot(times, F_tot, label='Total Cortisol', color='blue', alpha=0.1)
                    ax1.plot(times, res.T[1], label='Free Cortisol', color='green', alpha=0.1)
                    ax1.plot(times, E_tot, label='Total Cortisone', color='red', alpha=0.1)
                    ax1.plot(times, res.T[2], label='Free Cortisone', color='yellow', alpha=0.1)
                    ax2.plot(times, res.T[0], label='ACTH', color='orange', alpha=0.1)
                    n+=1
                else:
                    ax1.plot(times, F_tot, color='blue', alpha=0.1)
                    ax1.plot(times, res.T[1], color='green', alpha=0.1)
                    ax1.plot(times, E_tot, color='red', alpha=0.1)
                    ax1.plot(times, res.T[2], color='yellow', alpha=0.1)
                    ax2.plot(times, res.T[0], color='orange', alpha=0.1)
            ax1.set_title('Cortisol and Cortisone in Blood Plasma')
        ax2.set_title('ACTH in Blood Plasma')
        ax2.set_ylabel('pmol/L')
        ax2.set_xlabel('Time (minutes)')
    else:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 8))
        axes = [ax1, ax2, ax3, ax4]
        if plot_rejected:
            for par_i in pars_reject:
                res = dde_model.simulate(list(par_i), times, fitting=False, reject=False, data_max_time=data_max_time)
                F_tot = res.T[1]+res.T[3]
                E_tot = res.T[2]+res.T[4]
                ax1.plot(times, F_tot, color='grey', alpha=0.05)
                ax1.plot(times, res.T[1], color='grey', alpha=0.05)
                ax2.plot(times, E_tot, color='grey', alpha=0.05, linestyle = '--')
                ax2.plot(times, res.T[2], color='grey', alpha=0.05, linestyle = '--')
                ax3.plot(times, res.T[5], color='grey', alpha=0.05)
                ax3.plot(times, res.T[6], color='grey', alpha=0.05, linestyle = '--')
                ax4.plot(times, res.T[0], color='grey', alpha=0.05)
        n = 0
        F_tot_all = []
        E_tot_all = []
        ACTH_all = []
        for par_i in pars_accept:
            res = dde_model.simulate(list(par_i), times, fitting=False, reject=False, data_max_time=data_max_time)
            F_tot = res.T[1]+res.T[3]
            E_tot = res.T[2]+res.T[4]
            if n == 0:
                ax1.plot(times, F_tot, label='Total Cortisol', color='#E83151', alpha=0.02, linewidth = 0.2)
                ax2.plot(times, E_tot, label='Total Cortisone', color='#6461A0', alpha=0.02, linewidth = 0.2)
                ax3.plot(times, res.T[5], label='Free Cortisol', color='#E83151', alpha=0.02, linewidth = 0.2)
                ax3.plot(times, res.T[6], label='Free Cortisone', color='#6461A0', alpha=0.02, linewidth = 0.2)
                ax4.plot(times, res.T[0], label='ACTH', color='#FB8B24', alpha=0.2, linewidth = 0.2)
                n+=1
            else:
                ax1.plot(times, F_tot, color='#E83151', alpha=0.02, linewidth = 0.2)
                ax2.plot(times, E_tot, color='#6461A0', alpha=0.02, linewidth = 0.2)
                ax3.plot(times, res.T[5], color='#E83151', alpha=0.02, linewidth = 0.2)
                ax3.plot(times, res.T[6], color='#6461A0', alpha=0.02, linewidth = 0.2)
                ax4.plot(times, res.T[0], color='#FB8B24', alpha=0.02, linewidth = 0.2)
            F_tot_all.append(F_tot)
            E_tot_all.append(E_tot)
            ACTH_all.append(res.T[0])
        mean_F_tot = np.mean(F_tot_all, axis=0)
        mean_E_tot = np.mean(E_tot_all, axis=0)
        mean_ACTH = np.mean(ACTH_all, axis=0)
        min_diff = np.inf 
        weight_E_tot = np.mean(mean_F_tot)/np.mean(mean_E_tot)
        weight_ACTH = np.mean(mean_F_tot)/np.mean(mean_ACTH)
        for i in range(len(F_tot_all)):
            diff = np.sum(np.abs(F_tot_all[i]-mean_F_tot))+np.sum(np.abs(E_tot_all[i]-mean_E_tot))*weight_E_tot+np.sum(np.abs(ACTH_all[i]-mean_ACTH))*weight_ACTH
            if diff < min_diff:
                min_diff = diff
                closest_F_tot = F_tot_all[i]
                closest_E_tot = E_tot_all[i]
                closest_ACTH = ACTH_all[i]
        ax1.plot(times, mean_F_tot, label='Mean Total Cortisol', color='#E83151', alpha=0.8)
        ax1.plot(times, closest_F_tot, label='Representative median', color='#E83151', alpha=0.8, linestyle=':')
        ax1.plot(times, np.quantile(F_tot_all, 0.025, axis=0), label='95% CI', color='#E83151', alpha=0.4, linestyle='--')
        ax1.plot(times, np.quantile(F_tot_all, 0.975, axis=0), color='#E83151', alpha=0.4, linestyle='--')
        ax2.plot(times, mean_E_tot, label='Mean Total Cortisone', color='#6461A0', alpha=0.8)
        ax2.plot(times, closest_E_tot, label='Representative median', color='#6461A0', alpha=0.8, linestyle=':')
        ax2.plot(times, np.quantile(E_tot_all, 0.025, axis=0), label='95% CI', color='#6461A0', alpha=0.4, linestyle='--')
        ax2.plot(times, np.quantile(E_tot_all, 0.975, axis=0), color='#6461A0', alpha=0.4, linestyle='--')
        ax4.plot(times, mean_ACTH, label='Mean ACTH', color='#FB8B24', alpha=0.8)
        ax4.plot(times, closest_ACTH, label='Representative median', color='#FB8B24', alpha=0.8, linestyle=':')
        ax4.plot(times, np.quantile(ACTH_all, 0.025, axis=0), label='95% CI', color='#FB8B24', alpha=0.4, linestyle='--')
        ax4.plot(times, np.quantile(ACTH_all, 0.975, axis=0), color='#FB8B24', alpha=0.4, linestyle='--')
        ax2.set_ylabel('nmol/L')
        ax3.set_ylabel('nmol/L')
        ax4.set_ylabel('pmol/L')
        ax3.set_xlabel('Time (minutes)')
        ax4.set_xlabel('Time (minutes)')
        ax1.set_title('Cortisol in Blood Plasma')
        ax2.set_title('Cortisone in Blood Plasma')
        ax3.set_title('Cortisol and Cortisone in ISF')
        ax4.set_title('ACTH in Blood Plasma')
        ax1.set_ylim(bottom=0, top=1.2*np.max(np.quantile(F_tot_all, 0.975, axis=0)))
        ax2.set_ylim(bottom=0, top=1.2*np.max(np.quantile(E_tot_all, 0.975, axis=0)))
        ax4.set_ylim(bottom=0, top=1.2*np.max(np.quantile(ACTH_all, 0.975, axis=0)))
    ax1.set_ylabel('nmol/L')
    
    print(f"Plotting data for individual #{d_n}...")
    
    if m_n in ['1','2']:
        ax1.plot(timesBP, CORT, label='Cortisol data', color='blue', marker='o')
        ax2.plot(timesBP, ACTH, label='ACTH data', color='orange', marker='o')
        if m_n == '2':
            ax1.plot(timesBP, Cortisone, label='Cortisone data', color='red', marker='o')
    elif m_n in ['3a','3b','4','5','6']:
        ax1.plot(timesBP, CORT, label='Total Cortisol data', color='#E83151', marker='o')
        if m_n in ['3a','3b']:
            ax1.plot(timesBP, Cortisone, label='Total Cortisone data', color='red', marker='o')
            ax2.plot(timesBP, ACTH, label='ACTH data', color='orange', marker='o')
        elif m_n in ['4','5','6']:
            ax2.plot(timesBP, Cortisone, label='Total Cortisone data', color='#6461A0', marker='o')
            ax3.plot(timesISF, mCORT, label='Free Cortisol data', color='#E83151', marker='o', alpha=0.8)
            ax3.plot(timesISF, mCortisone, label='Free Cortisone data', color='#6461A0', marker='o', alpha=0.8)
            ax4.plot(timesBP, ACTH, label='ACTH data', color='#FB8B24', marker='o')
            ax3.set_ylim(bottom=0, top=1.2*np.max([np.max(mCORT), np.max(mCortisone)]))
    for ax in axes:
        ax.set_xlim(list(times)[0], list(times)[-1])
        for i in range(days_to_keep):
            ax.axvline(x=day_len*i, color='gray', linestyle='--') 
        ax.legend()

    plt.suptitle('Corticosteroid and ACTH Levels Over Time')
    plt.savefig(m_traj_file)
    plt.close(fig)
