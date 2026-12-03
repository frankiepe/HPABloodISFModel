import math
import pints
from ddeint import ddeint
import numpy as np
from . import day_len, PARAMETER_BOUNDARIES
from .boundaries import Model3aBoundaries, Model5Boundaries, Model6Boundaries
from scipy import signal as scipy_signal
from juliacall import Main as jl
from juliacall import JuliaError
HPADDEModels = jl.seval("HPADDEModels")
DDE = jl.seval("DelayDiffEq")
DiffEq = jl.seval("DifferentialEquations")

jl.seval("""
using .DelayDiffEq, .DifferentialEquations

function solve_dde_fast(prob, new_p, lags, alg, reltol, abstol, first_saved_idx, data_max_time=nothing, step=nothing, day_len=nothing)
    p_jl = Vector{Float64}(collect(new_p))
    lags_jl = Vector{Float64}(collect(lags))
    new_prob = remake(prob, p=p_jl, constant_lags=lags_jl)
    sol = solve(new_prob, alg, reltol=reltol, abstol=abstol)
    if isnothing(data_max_time)
        return permutedims(Array(sol[:, first_saved_idx:end]))
    else
        model_max_idx = argmax(sol[6, first_saved_idx:end])
        model_max_time = (model_max_idx-1)*step
        diff_idx = Int((model_max_time - data_max_time)/step)
        if diff_idx > 0
            diff_idx_temp = Int(diff_idx - (day_len/step))
            return permutedims(Array(sol[:, (first_saved_idx+diff_idx_temp):(end+diff_idx_temp)])), diff_idx
        else
            return permutedims(Array(sol[:, (first_saved_idx+diff_idx):(end+diff_idx)])), diff_idx
        end
    end
end
""")

class BaseHPAModel(pints.ForwardModel):
    def __init__(self,
                 parameters,
                 fixed_pars,
                 init_conds,
                 times,
                 signal_range = (5,14),
                 num_days=6,
                 days_to_keep=1,
                 step=1,
                 reject=True,
                 reltol=1e-5,
                 abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()['1']
        self.alg = DDE.MethodOfSteps(DiffEq.Tsit5())
        self.model = HPADDEModels.BaseHPAModel
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        C_0 = self.init_conds['C']
        self.u0 = jl.Vector[jl.Float64]([A_0, C_0])
        jl.seval(f"h(p, t) = [{A_0}, {C_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True, fail_flags=False):
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_c = par_dict['gamma_c'] # Cortisol degradation rate
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_c = par_dict['K_c'] # Cortisol receptor half-saturation constant
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_c = par_dict['m_c'] # Hill coefficient for CORT feedback
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_c, K_a, K_c, m_a, m_c, tau, alpha, lambda_a, lambda_s, t_s, sigma)

        try:
            result = jl.solve_dde_fast(
                self.base_prob, p, lags, self.alg, 
                self.reltol, self.abstol, self.truncate_idx + 1
            )
        except JuliaError:
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)        

        if fitting:
            # Find nearest indices
            indices = np.searchsorted(self.times_fitting, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=times, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=times)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
            else:
                prop_day = 1
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
        
        return result

    def n_outputs(self):
        return 2

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return pints.RectangularBoundaries(lowerbounds, upperbounds)

    # Function to reject parameter combination if number of peaks are outside a plausible range
    # Or if time between peaks is less than 1hr or greater than 8hrs
    def reject_parameter_combination(self, result, prop_day, times, fail_flags=False):
        lower_bound, upper_bound = self.signal_range
        signals_ACTH, _ = scipy_signal.find_peaks(result[:, 0])
        signals_CORT, _ = scipy_signal.find_peaks(result[:, 1])
        signal_times = times[signals_CORT]
        if len(signal_times)>0:
            period_CORT = np.append(np.diff(signal_times), day_len-signal_times[-1]+signal_times[0])
        if fail_flags:
            fail_flags_dict = {'CORT_peaks': False, 'ACTH_peaks': False, 
                               'CORT_period_min': False, 'CORT_period_max': False}
            if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
                fail_flags_dict['CORT_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
                fail_flags_dict['ACTH_peaks'] = True
            if len(signal_times)>0:
                if min(period_CORT) < 60:
                    fail_flags_dict['CORT_period_min'] = True
                if max(period_CORT) > 480:
                    fail_flags_dict['CORT_period_max'] = True
            else:
                fail_flags_dict['CORT_period_min'] = True
                fail_flags_dict['CORT_period_max'] = True
            return fail_flags_dict
        if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
            return True
        elif min(period_CORT) < 60 or max(period_CORT) > 480:
            return True
        return False
    
class HPAModelFEInter(pints.ForwardModel):
    def __init__(self,
                 parameters,
                 fixed_pars,
                 init_conds,
                 times,
                 signal_range = (5,14),
                 num_days=6,
                 days_to_keep=1,
                 step=1,
                 reject=True,
                 reltol=1e-5,
                 abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()['2']
        self.alg = DDE.MethodOfSteps(DiffEq.Tsit5())
        self.model = HPADDEModels.HPAModelFEInter
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        F_0 = self.init_conds['F']
        E_0 = self.init_conds['E']
        self.u0 = jl.Vector[jl.Float64]([A_0, F_0, E_0])
        jl.seval(f"h(p, t) = [{A_0}, {F_0}, {E_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True, fail_flags=False):
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_f = par_dict['gamma_f'] # Cortisol degradation rate
        gamma_e = par_dict['gamma_e'] # Cortisone degradation rate (new param)
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_f = par_dict['K_f'] # Cortisol receptor half-saturation constant
        K_mf = par_dict['K_mf'] # Cortisol conc. when F->E reaction rate is half V_f (new param)
        K_me = par_dict['K_me'] # Cortisone conc. when E->F reaction rate is half V_e (new param)
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_f = par_dict['m_f'] # Hill coefficient for CORT feedback
        V_f = par_dict['V_f'] # Max. cortisol to cortisone rate (new param)
        V_e = par_dict['V_e'] # Max. cortisone to cortisol rate (new param)
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_f, gamma_e, K_a, K_f, K_mf, K_me, m_a, m_f, 
             V_f, V_e, tau, alpha, lambda_a, lambda_s, t_s, sigma)
        
        # Define DDE problem and solve
        try:
            result = jl.solve_dde_fast(
                self.base_prob, p, lags, self.alg,
                self.reltol, self.abstol, self.truncate_idx + 1
            )
        except JuliaError:
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)

        if fitting:
            # Find nearest indices
            indices = np.searchsorted(self.times_fitting, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=times, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=times)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
            else:
                prop_day = 1
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)):
                        return np.full((len(result), np.shape(result)[1]), 5000)

        return result

    def n_outputs(self):
        return 3

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return pints.RectangularBoundaries(lowerbounds, upperbounds)

    # Function to reject parameter combination if number of peaks are outside a plausible range
    # Or if time between peaks is less than 1hr or greater than 8hrs
    def reject_parameter_combination(self, result, prop_day, times, fail_flags=False):
        lower_bound, upper_bound = self.signal_range
        signals_ACTH, _ = scipy_signal.find_peaks(result[:, 0])
        signals_CORT, _ = scipy_signal.find_peaks(result[:, 1])
        signals_cortisone, _ = scipy_signal.find_peaks(result[:, 2])
        signal_times_CORT = times[signals_CORT]
        signal_times_cortisone = times[signals_cortisone]
        if len(signal_times_CORT)>0:
            period_CORT = np.append(np.diff(signal_times_CORT), day_len-signal_times_CORT[-1]+signal_times_CORT[0])
        if len(signal_times_cortisone)>0:
            period_cortisone = np.append(np.diff(signal_times_cortisone), day_len-signal_times_cortisone[-1]+signal_times_cortisone[0])
        if fail_flags:
            fail_flags_dict = {'CORT_peaks': False, 'ACTH_peaks': False, 'cortisone_peaks': False, 'CORT_period_min': False, 
                    'CORT_period_max': False, 'cortisone_period_min': False, 'cortisone_period_max': False,
                    'CORT_max': False, 'cortisone_max': False, 'ACTH_max': False}
            if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
                fail_flags_dict['CORT_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
                fail_flags_dict['ACTH_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_cortisone) <= int(prop_day*upper_bound)):
                fail_flags_dict['cortisone_peaks'] = True
            if len(signal_times_CORT)>0:
                if min(period_CORT) < 60:
                    fail_flags_dict['CORT_period_min'] = True
                if max(period_CORT) > 480:
                    fail_flags_dict['CORT_period_max'] = True
            else:
                fail_flags_dict['CORT_period_min'] = True
                fail_flags_dict['CORT_period_max'] = True
            if len(signal_times_cortisone)>0:
                if min(period_cortisone) < 60:
                    fail_flags_dict['cortisone_period_min'] = True
                if max(period_cortisone) > 480:
                    fail_flags_dict['cortisone_period_max'] = True
            else:
                fail_flags_dict['cortisone_period_min'] = True
                fail_flags_dict['cortisone_period_max'] = True
            if max(result[:, 1]) > 500:
                fail_flags_dict['CORT_max'] = True
            if max(result[:, 2]) > 100:
                fail_flags_dict['cortisone_max'] = True
            if max(result[:, 0]) > 50:
                fail_flags_dict['ACTH_max'] = True
            return fail_flags_dict
        if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_cortisone) <= int(prop_day*upper_bound)):
                    return True
        elif min(period_CORT) < 60 or max(period_CORT) > 480 or min(period_cortisone) < 60 or max(period_cortisone) > 480:
            return True
        return False

class HPAModelFEInterCBGAlbSimple(pints.ForwardModel):
    def __init__(self,
                    parameters,
                    fixed_pars,
                    init_conds,
                    times,
                    signal_range = (5,14),
                    num_days=6,
                    days_to_keep=1,
                    step=1,
                    reject=True,
                    reltol=1e-5,
                    abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()['3a']
        self.alg = DDE.MethodOfSteps(DiffEq.Rosenbrock23())
        self.model = HPADDEModels.HPAModelFEInterCBGAlbSimple
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        F_0 = self.init_conds['F']
        E_0 = self.init_conds['E']
        F_bound_0 = self.init_conds['F_bound']
        E_bound_0 = self.init_conds['E_bound']
        self.u0 = jl.collect(np.array([A_0, F_0, E_0, F_bound_0, E_bound_0], dtype=np.float64))
        jl.seval(f"h(p, t) = [{A_0}, {F_0}, {E_0}, {F_bound_0}, {E_bound_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True, fail_flags=False):
        
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_f = par_dict['gamma_f'] # Cortisol degradation rate
        gamma_e = par_dict['gamma_e'] # Cortisone degradation rate
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_f = par_dict['K_f'] # Cortisol receptor half-saturation constant
        K_mf = par_dict['K_mf'] # Cortisol conc. when F->E reaction rate is half V_f
        K_me = par_dict['K_me'] # Cortisone conc. when E->F reaction rate is half V_e
        k_Fon = par_dict['k_Fon'] # F protein on-binding rate
        k_Foff = par_dict['k_Fd']*k_Fon # F protein off-binding rate
        k_Eon = par_dict['k_Eon'] # E protein on-binding rate
        k_Eoff = par_dict['k_Ed']*k_Eon # E protein off-binding rate
        P_tot = par_dict['P_tot'] # Total protein concentration
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_f = par_dict['m_f'] # Hill coefficient for CORT feedback
        V_f = par_dict['V_f'] # Max. cortisol to cortisone rate
        V_e = par_dict['V_e'] # Max. cortisone to cortisol rate
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_f, gamma_e, K_a, K_f, K_mf, K_me, k_Fon, k_Foff, k_Eon, 
             k_Eoff, P_tot, m_a, m_f, V_f, V_e, tau, alpha, lambda_a, lambda_s, t_s, sigma)
        
        # Define DDE problem and solve
        try:
            result = jl.solve_dde_fast(
                self.base_prob, p, lags, self.alg,
                self.reltol, self.abstol, self.truncate_idx + 1
            )
        except JuliaError:
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)

        if fitting:
            # Find nearest indices
            indices = np.searchsorted(self.times_fitting, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=times, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=times)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
            else:
                prop_day = 1
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
            
        return result

    def n_outputs(self):
        return 5

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return Model3aBoundaries(lowerbounds, upperbounds)

    ## Function to reject parameter combination if number of peaks are outside a plausible range
    # Or if the ratio of free cortisol to total cortisol exceeds 0.2
    # Or if the ratio of free cortisone to total cortisone exceeds 0.4
    # Or if the min time between peaks is less than 1hr
    # Or if the max time between peaks is more than 8hrs
    def reject_parameter_combination(self, result, prop_day, times, fail_flags=False):
        lower_bound, upper_bound = self.signal_range
        total_CORT = result[:, 1]+result[:, 3]
        total_cortisone = result[:, 2]+result[:, 4]
        signals_ACTH, _ = scipy_signal.find_peaks(result[:, 0])
        signals_CORT, _ = scipy_signal.find_peaks(total_CORT)
        signals_cortisone, _ = scipy_signal.find_peaks(total_cortisone)
        signal_times_CORT = times[signals_CORT]
        signal_times_cortisone = times[signals_cortisone]
        if len(signal_times_CORT)>0:
            period_CORT = np.append(np.diff(signal_times_CORT), day_len-signal_times_CORT[-1]+signal_times_CORT[0])
        if len(signal_times_cortisone)>0:
            period_cortisone = np.append(np.diff(signal_times_cortisone), day_len-signal_times_cortisone[-1]+signal_times_cortisone[0])
        if fail_flags:
            fail_flags_dict = {'CORT_peaks': False, 'ACTH_peaks': False, 'cortisone_peaks': False,
                               'CORT_ratio': False, 'cortisone_ratio': False, 'CORT_period_min': False, 
                               'CORT_period_max': False, 'cortisone_period_min': False, 'cortisone_period_max': False,
                               'CORT_max': False, 'cortisone_max': False, 'ACTH_max': False}
            if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
                fail_flags_dict['CORT_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
                fail_flags_dict['ACTH_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_cortisone) <= int(prop_day*upper_bound)):
                fail_flags_dict['cortisone_peaks'] = True
            if (result[:, 1]/total_CORT).max() > 0.2:
                fail_flags_dict['CORT_ratio'] = True
            if (result[:, 2]/total_cortisone).max() > 0.4:
                fail_flags_dict['cortisone_ratio'] = True
            if len(signal_times_CORT)>0:
                if min(period_CORT) < 60:
                    fail_flags_dict['CORT_period_min'] = True
                if max(period_CORT) > 480:
                    fail_flags_dict['CORT_period_max'] = True
            else:
                fail_flags_dict['CORT_period_min'] = True
                fail_flags_dict['CORT_period_max'] = True
            if len(signal_times_cortisone)>0:
                if min(period_cortisone) < 60:
                    fail_flags_dict['cortisone_period_min'] = True
                if max(period_cortisone) > 480:
                    fail_flags_dict['cortisone_period_max'] = True
            else:
                fail_flags_dict['cortisone_period_min'] = True
                fail_flags_dict['cortisone_period_max'] = True
            if max(total_CORT) > 500:
                fail_flags_dict['CORT_max'] = True
            if max(total_cortisone) > 100:
                fail_flags_dict['cortisone_max'] = True
            if max(result[:, 0]) > 50:
                fail_flags_dict['ACTH_max'] = True
            return fail_flags_dict
        if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_cortisone) <= int(prop_day*upper_bound)):
            return True
        elif (result[:, 1]/total_CORT).max() > 0.2 or (result[:, 2]/total_cortisone).max() > 0.4:
            return True
        elif min(period_CORT) < 60 or max(period_CORT) > 480 or min(period_cortisone) < 60 or max(period_cortisone) > 480:
            return True
        return False

class HPAModelFEInterCBGAlb(pints.ForwardModel):
    def __init__(self,
                    parameters,
                    fixed_pars,
                    init_conds,
                    times,
                    signal_range = (5,14),
                    num_days=6,
                    days_to_keep=1,
                    step=1,
                    reject=True,
                    reltol=1e-5,
                    abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()
        self.alg = DDE.MethodOfSteps(DiffEq.Tsit5())
        self.model = HPADDEModels.HPAModelFEInterCBGAlb
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        F_0 = self.init_conds['F']
        E_0 = self.init_conds['E']
        F_CBG_0 = self.init_conds['F_CBG']
        F_Alb_0 = self.init_conds['F_Alb'] 
        E_CBG_0 = self.init_conds['E_CBG'] 
        E_Alb_0 = self.init_conds['E_Alb'] 
        CBG_0 = self.init_conds['CBG'] 
        Alb_0 = self.init_conds['Alb']
        self.u0 = jl.collect(np.array([A_0, F_0, E_0, F_CBG_0, F_Alb_0, E_CBG_0, E_Alb_0, CBG_0, Alb_0], dtype=np.float64))  
        jl.seval(f"h(p, t) = [{A_0}, {F_0}, {E_0}, {F_CBG_0}, {F_Alb_0}, {E_CBG_0}, {E_Alb_0}, {CBG_0}, {Alb_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True):
        
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_f = par_dict['gamma_f'] # Cortisol degradation rate
        gamma_e = par_dict['gamma_e'] # Cortisone degradation rate
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_f = par_dict['K_f'] # Cortisol receptor half-saturation constant
        K_mf = par_dict['K_mf'] # Cortisol conc. when F->E reaction rate is half V_f
        K_me = par_dict['K_me'] # Cortisone conc. when E->F reaction rate is half V_e
        k_1 = par_dict['k_1'] # F:CBG on-binding rate (new param)
        k_2 = par_dict['k_2'] # F:CBG off-binding rate (new param)
        k_3 = par_dict['k_3'] # F:Alb on-binding rate (new param)
        k_4 = par_dict['k_4'] # F:Alb off-binding rate (new param)
        k_5 = par_dict['k_5'] # E:CBG on-binding rate (new param)
        k_6 = par_dict['k_6'] # E:CBG off-binding rate (new param)
        k_7 = par_dict['k_7'] # E:Alb on-binding rate (new param)
        k_8 = par_dict['k_8'] # E:Alb off-binding rate (new param)
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_f = par_dict['m_f'] # Hill coefficient for CORT feedback
        V_f = par_dict['V_f'] # Max. cortisol to cortisone rate
        V_e = par_dict['V_e'] # Max. cortisone to cortisol rate
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_f, gamma_e, K_a, K_f, K_mf, K_me, k_1, k_2, k_3, k_4, k_5, 
             k_6, k_7, k_8, m_a, m_f, V_f, V_e, tau, alpha, lambda_a, lambda_s, t_s, sigma)
        
        # Define DDE problem and solve
        try:
            result = jl.solve_dde_fast(
                self.base_prob, p, lags, self.alg,
                self.reltol, self.abstol, self.truncate_idx + 1
            )
        except JuliaError:
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)

        if fitting:
            # Find nearest indices
            indices = np.searchsorted(self.times_fitting, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
            else:
                prop_day = 1
            if (self.reject_parameter_combination(result, prop_day)):
                return np.full((len(result), np.shape(result)[1]), 5000)

        return result

    def n_outputs(self):
        return 9

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return pints.RectangularBoundaries(lowerbounds, upperbounds)

    # Function to reject parameter combination if number of peaks are outside a plausible range
    def reject_parameter_combination(self, result, prop_day):
        for i in range(result.shape[1]):
            if i <= 2: # only check first three states
                signals, _ = scipy_signal.find_peaks(result[:, i])
                number_of_signals = len(signals)

                lower_bound, upper_bound = self.signal_range

                if not (int(prop_day*lower_bound) <= number_of_signals <= int(prop_day*upper_bound)): 
                    return True
        
        return False
    
class HPAModelFEInterCBGAlbBloodISF(pints.ForwardModel):
    def __init__(self,
                    parameters,
                    fixed_pars,
                    init_conds,
                    times,
                    signal_range = (5,14),
                    num_days=6,
                    days_to_keep=1,
                    step=1,
                    reject=True,
                    reltol=1e-5,
                    abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()
        self.alg = DDE.MethodOfSteps(DiffEq.Tsit5())
        self.model = HPADDEModels.HPAModelFEInterCBGAlbBloodISF
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        F_B_0 = self.init_conds['F_B']
        E_B_0 = self.init_conds['E_B']
        F_bound_0 = self.init_conds['F_bound']
        E_bound_0 = self.init_conds['E_bound']
        F_I_0 = self.init_conds['F_I']
        E_I_0 = self.init_conds['E_I']
        self.u0 = jl.collect(np.array([A_0, F_B_0, E_B_0, F_bound_0, E_bound_0, F_I_0, E_I_0], dtype=np.float64))  
        jl.seval(f"h(p, t) = [{A_0}, {F_B_0}, {E_B_0}, {F_bound_0}, {E_bound_0}, {F_I_0}, {E_I_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True):

        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_f_b = par_dict['gamma_f_b'] # Cortisol degradation rate in BP
        gamma_f_i = par_dict['gamma_f_i'] # Cortisol degradation rate in ISF (new param)
        gamma_e_b = par_dict['gamma_e_b'] # Cortisone degradation rate in BP
        gamma_e_i = par_dict['gamma_e_i'] # Cortisone degradation rate in ISF (new param)
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_f = par_dict['K_f'] # Cortisol receptor half-saturation constant
        K_mf = par_dict['K_mf'] # Cortisol conc. when F->E reaction rate is half V_f
        K_me = par_dict['K_me'] # Cortisone conc. when E->F reaction rate is half V_e
        k_Fon = par_dict['k_Fon'] # F protein on-binding rate
        k_Foff = par_dict['k_Foff'] # F protein off-binding rate
        k_Eon = par_dict['k_Eon'] # E protein on-binding rate
        k_Eoff = par_dict['k_Eoff'] # E protein off-binding rate
        k_BI_F = par_dict['k_BI_F'] # Cortisol permeability constant (new param)
        k_BI_E = par_dict['k_BI_E'] # Cortisone permeability constant (new param)
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_f = par_dict['m_f'] # Hill coefficient for CORT feedback
        V_f = par_dict['V_f'] # Max. cortisol to cortisone rate
        V_e = par_dict['V_e'] # Max. cortisone to cortisol rate
        V_B = par_dict['V_B'] # Vascular distribution volume (new param)
        V_I = par_dict['V_I'] # ISF distribution volume (new param)
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_f_b, gamma_f_i, gamma_e_b, gamma_e_i, K_a, K_f, K_mf, K_me, 
             k_Fon, k_Foff, k_Eon, k_Eoff, k_BI_F, k_BI_E, m_a, m_f, V_f, V_e, V_B, V_I, 
             tau, alpha, lambda_a, lambda_s, t_s, sigma)
        
        # Define DDE problem and solve
        try:
            result = jl.solve_dde_fast(
                self.base_prob, p, lags, self.alg,
                self.reltol, self.abstol, self.truncate_idx + 1
            )
        except JuliaError:
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)

        if fitting:
            indices = np.searchsorted(self.times_fitting, times)
            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
                if (self.reject_parameter_combination(result, prop_day, times=times)):
                    return np.full((len(result), np.shape(result)[1]), 5000)
            else:
                prop_day = 1
                if (self.reject_parameter_combination(result, prop_day, times=self.times_fitting)):
                    return np.full((len(result), np.shape(result)[1]), 5000)

        return result

    def n_outputs(self):
        return 7

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return pints.RectangularBoundaries(lowerbounds, upperbounds)

    ## Function to reject parameter combination if number of peaks are outside a plausible range
    # Or if the ratio of free cortisol to total cortisol exceeds 0.2
    # Or if the min time between peaks is less than 1hr
    # Or if the max time between peaks is more than 8hrs
    def reject_parameter_combination(self, result, prop_day, times):
        lower_bound, upper_bound = self.signal_range
        total_CORT = result[:, 1]+result[:, 3]
        signals_ACTH, _ = scipy_signal.find_peaks(result[:, 0])
        signals_CORT, _ = scipy_signal.find_peaks(total_CORT)
        signal_times = times[signals_CORT]
        if len(signal_times)>0:
            period_CORT = np.append(np.diff(signal_times), day_len-signal_times[-1]+signal_times[0])
        if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
            return True
        elif (result[:, 1]/total_CORT).max() > 0.2:
            return True
        elif min(period_CORT) < 60 or max(period_CORT) > 480:
            return True
        return False

class HPAModelFEInterBothCBGAlbBloodISF(pints.ForwardModel):
    def __init__(self,
                    parameters,
                    fixed_pars,
                    init_conds,
                    times,
                    signal_range = (5,14),
                    num_days=6,
                    days_to_keep=1,
                    step=1,
                    reject=True,
                    reltol=1e-5,
                    abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.warmup = num_days - days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()['5']
        self.alg = DDE.MethodOfSteps(DiffEq.Rosenbrock23())
        self.model = HPADDEModels.HPAModelFEInterBothCBGAlbBloodISF
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        F_B_0 = self.init_conds['F_B']
        E_B_0 = self.init_conds['E_B']
        F_bound_0 = self.init_conds['F_bound']
        E_bound_0 = self.init_conds['E_bound']
        F_I_0 = self.init_conds['F_I']
        E_I_0 = self.init_conds['E_I']
        self.u0 = jl.collect(np.array([A_0, F_B_0, E_B_0, F_bound_0, E_bound_0, F_I_0, E_I_0], dtype=np.float64))
        jl.seval(f"h(p, t) = [{A_0}, {F_B_0}, {E_B_0}, {F_bound_0}, {E_bound_0}, {F_I_0}, {E_I_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True, fail_flags=False, data_max_time=None):
        
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_f_i = par_dict['gamma_f_i'] # Cortisol degradation rate in ISF
        gamma_e_i = par_dict['gamma_e_i'] # Cortisone degradation rate in ISF
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_f = par_dict['K_f'] # Cortisol receptor half-saturation constant
        K_mfB = par_dict['K_mfB'] # Cortisol conc. when F->E reaction rate is half V_f_b in BP
        K_meB = par_dict['rK_meB']*K_mfB # Cortisone conc. when E->F reaction rate is half V_e_b in BP
        K_mfI = par_dict['K_mfI'] # Cortisol conc. when F->E reaction rate is half V_f_i in ISF (new param)
        K_meI = par_dict['rK_meI']*K_mfI # Cortisone conc. when E->F reaction rate is half V_e_i in ISF (new param)
        k_Fon = par_dict['k_Fon'] # F protein on-binding rate
        k_Foff = par_dict['k_Fd']*k_Fon # F protein off-binding rate
        k_Eon = par_dict['k_Eon'] # E protein on-binding rate
        k_Eoff = par_dict['k_Ed']*k_Eon # E protein off-binding rate
        P_tot = par_dict['P_tot'] # Total protein concentration
        k_BI = par_dict['k_BI'] # Permeability constant
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_f = par_dict['m_f'] # Hill coefficient for CORT feedback
        V_f_b = par_dict['V_f_b'] # Max. cortisol to cortisone rate in BP
        V_e_b = par_dict['rV_e_b']*V_f_b # Max. cortisone to cortisol rate in BP
        V_f_i = par_dict['V_f_i'] # Max. cortisol to cortisone rate in ISF (new param)
        V_e_i = par_dict['rV_e_i']*V_f_i # Max. cortisone to cortisol rate in ISF (new param)
        V_B = par_dict['V_B'] # Vascular distribution volume
        V_I = par_dict['rBI']*V_B # ISF distribution volume
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_f_i, gamma_e_i, K_a, K_f, K_mfB, K_meB, K_mfI, K_meI, k_Fon, k_Foff, k_Eon, k_Eoff, P_tot, k_BI, m_a, m_f, 
             V_f_b, V_e_b, V_f_i, V_e_i, V_B, V_I, tau, alpha, lambda_a, lambda_s, t_s, sigma)
        
        # Define DDE problem and solve
        try:
            if data_max_time is None:
                result = jl.solve_dde_fast(
                    self.base_prob, p, lags, self.alg,
                    self.reltol, self.abstol, self.truncate_idx + 1
                )
                diff_idx = 0
            else:
                result, diff_idx = jl.solve_dde_fast(
                    self.base_prob, p, lags, self.alg,
                    self.reltol, self.abstol, self.truncate_idx + 1, data_max_time, self.step, day_len
                )
                t_s = t_s + diff_idx*self.step
        except JuliaError:
            diff_idx = 0
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)

        if fitting:
            if diff_idx != 0:
                self.times_fitting = self.times[(self.truncate_idx-diff_idx):] - self.times[self.truncate_idx-diff_idx]

            # Find nearest indices
            indices = np.searchsorted(self.times_fitting, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            # Calculate CRH values at max/min times for the day (using derivative of CRH function)
            t_maxmin = [t_s+(day_len*(k*np.pi-sigma*((-1)**k)))/(2*np.pi) for k in [1,2]]
            crh = [self.crh(t, t_s=t_s, lambda_a=lambda_a, lambda_s=lambda_s, sigma=sigma) for t in t_maxmin]
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=times, crh=crh, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=times, crh=crh)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
            else:
                prop_day = 1
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=self.times_fitting, crh=crh, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=self.times_fitting, crh=crh)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
        return result

    def n_outputs(self):
        return 7

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return Model5Boundaries(lowerbounds, upperbounds)

    ## Function to reject parameter combination if number of peaks are outside a plausible range
    # Or if the ratio of free cortisol to total cortisol exceeds 0.1
    # Or if the ratio of free cortisone to total cortisone exceeds 0.4
    # Or if the min time between peaks is less than 1hr
    # Or if the max time between peaks is more than 8hrs
    def reject_parameter_combination(self, result, prop_day, times, crh, fail_flags=False):
        lower_bound, upper_bound = self.signal_range
        total_CORT = result[:, 1]+result[:, 3]
        total_cortisone = result[:, 2]+result[:, 4]
        signals_ACTH, _ = scipy_signal.find_peaks(result[:, 0])
        signals_CORT, _ = scipy_signal.find_peaks(total_CORT)
        signals_cortisone, _ = scipy_signal.find_peaks(total_cortisone)
        signal_times_CORT = times[signals_CORT]
        signal_times_cortisone = times[signals_cortisone]
        max_crh=max(crh)
        CORT_ratio = result[:, 1]/total_CORT
        cortisone_ratio = result[:, 2]/total_cortisone
        CORT_ratio_max = CORT_ratio.max()
        CORT_ratio_min = CORT_ratio.min()
        cortisone_ratio_max = cortisone_ratio.max()
        cortisone_ratio_min = cortisone_ratio.min()
        low_bound = int(prop_day*lower_bound)
        upp_bound = int(prop_day*upper_bound)
        if len(signal_times_CORT)>0:
            period_CORT = np.append(np.diff(signal_times_CORT), day_len-signal_times_CORT[-1]+signal_times_CORT[0])
        if len(signal_times_cortisone)>0:
            period_cortisone = np.append(np.diff(signal_times_cortisone), day_len-signal_times_cortisone[-1]+signal_times_cortisone[0])
        if fail_flags:
            fail_flags_dict = {'CORT_peaks': False, 'ACTH_peaks': False, 'cortisone_peaks': False,
                                'CORT_ratio': False, 'cortisone_ratio': False, 'CORT_period_min': False, 
                                'CORT_period_max': False, 'cortisone_period_min': False, 'cortisone_period_max': False,
                                'CORT_max': False, 'cortisone_max': False, 'ACTH_max': False, 'max_CRH': False}
            if not (low_bound <= len(signals_CORT) <= upp_bound):
                fail_flags_dict['CORT_peaks'] = True
            if not (low_bound <= len(signals_ACTH) <= upp_bound):
                fail_flags_dict['ACTH_peaks'] = True
            if not (low_bound <= len(signals_cortisone) <= upp_bound):
                fail_flags_dict['cortisone_peaks'] = True
            if CORT_ratio_max > 0.1 or CORT_ratio_min < 0.02:
                fail_flags_dict['CORT_ratio'] = True
            if cortisone_ratio_max > 0.25 or cortisone_ratio_min < 0.1:
                fail_flags_dict['cortisone_ratio'] = True
            if len(signal_times_CORT)>0:
                if min(period_CORT) < 60:
                    fail_flags_dict['CORT_period_min'] = True
                if max(period_CORT) > 480:
                    fail_flags_dict['CORT_period_max'] = True
            else:
                fail_flags_dict['CORT_period_min'] = True
                fail_flags_dict['CORT_period_max'] = True
            if len(signal_times_cortisone)>0:
                if min(period_cortisone) < 60:
                    fail_flags_dict['cortisone_period_min'] = True
                if max(period_cortisone) > 480:
                    fail_flags_dict['cortisone_period_max'] = True
            else:
                fail_flags_dict['cortisone_period_min'] = True
                fail_flags_dict['cortisone_period_max'] = True
            if max(total_CORT) > 500:
                fail_flags_dict['CORT_max'] = True
            if max(total_cortisone) > 100:
                fail_flags_dict['cortisone_max'] = True
            if max(result[:, 0]) > 50:
                fail_flags_dict['ACTH_max'] = True
            if max_crh > 200:
                fail_flags_dict['max_CRH'] = True
            return fail_flags_dict
        if not (low_bound <= len(signals_CORT) <= upp_bound):
            return True
        elif not (low_bound <= len(signals_ACTH) <= upp_bound):
            return True
        elif not (low_bound <= len(signals_cortisone) <= upp_bound):
            return True
        elif CORT_ratio_max > 0.1 or CORT_ratio_min < 0.02 or cortisone_ratio_max > 0.25 or cortisone_ratio_min < 0.1:
            return True
        elif min(period_CORT) < 60 or max(period_CORT) > 480 or min(period_cortisone) < 60 or max(period_cortisone) > 480:
            return True
        elif max_crh > 200:
            return True
        return False

class HPAModelFEInterISFOnlyCBGAlbBloodISF(pints.ForwardModel):
    def __init__(self,
                    parameters,
                    fixed_pars,
                    init_conds,
                    times,
                    signal_range = (5,14),
                    num_days=6,
                    days_to_keep=1,
                    step=1,
                    reject=True,
                    reltol=1e-5,
                    abstol=1e-4):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.init_conds = init_conds
        self.times = times
        self.tspan = (0.0, day_len*num_days)
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()['6']
        self.alg = DDE.MethodOfSteps(DiffEq.Rosenbrock23())
        self.model = HPADDEModels.HPAModelFEInterISFOnlyCBGAlbBloodISF
        self.truncate_idx = int((self.length_model/self.step)*(self.num_days-self.days_to_keep))
        self.times_fitting = self.times[self.truncate_idx:] - self.times[self.truncate_idx]
        self.reltol = reltol
        self.abstol = abstol
        p = jl.seval(f"ntuple(i -> 1, {len(self.all_pars)})")
        A_0 = self.init_conds['A']
        F_B_0 = self.init_conds['F_B']
        E_B_0 = self.init_conds['E_B']
        F_bound_0 = self.init_conds['F_bound']
        E_bound_0 = self.init_conds['E_bound']
        F_I_0 = self.init_conds['F_I']
        E_I_0 = self.init_conds['E_I']
        self.u0 = jl.collect(np.array([A_0, F_B_0, E_B_0, F_bound_0, E_bound_0, F_I_0, E_I_0], dtype=np.float64))
        jl.seval(f"h(p, t) = [{A_0}, {F_B_0}, {E_B_0}, {F_bound_0}, {E_bound_0}, {F_I_0}, {E_I_0}]")
        self.h = jl.h
        self.base_prob = DDE.DDEProblem(self.model, self.u0, self.h, self.tspan, p, constant_lags = [1], saveat = self.times)

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
        if symmetric:
            return 70*math.cos(2*math.pi*(t/T_c)) + 75

        def _resolve(name, value):
            if value is not None:
                return value
            if name in self.parameters:
                return self.parameters[name]
            if name in self.fixed_pars:
                return self.fixed_pars[name]
            raise KeyError(f"CRH parameter '{name}' is missing")

        t_s = _resolve('t_s', t_s)
        lambda_a = _resolve('lambda_a', lambda_a)
        lambda_s = _resolve('lambda_s', lambda_s)
        sigma = _resolve('sigma', sigma)

        return lambda_a * math.exp(
            lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
        )

    def simulate(self, parameters, times, fitting=True, reject=True, fail_flags=False):
        
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        # HPC parameters
        gamma_a = par_dict['gamma_a'] # ACTH degradation rate
        gamma_f_b = par_dict['gamma_f_b'] # Cortisol degradation rate in BP
        gamma_f_i = par_dict['gamma_f_i'] # Cortisol degradation rate in ISF
        gamma_e_b = par_dict['gamma_e_b'] # Cortisone degradation rate in BP
        gamma_e_i = par_dict['gamma_e_i'] # Cortisone degradation rate in ISF
        K_a = par_dict['K_a'] # ACTH receptor half-saturation constant
        K_f = par_dict['K_f'] # Cortisol receptor half-saturation constant
        K_mfI = par_dict['K_mfI'] # Cortisol conc. when F->E reaction rate is half V_f_i in ISF
        K_meI = par_dict['K_meI'] # Cortisone conc. when E->F reaction rate is half V_e_i in ISF
        k_Fon = par_dict['k_Fon'] # F protein on-binding rate
        k_Foff = par_dict['k_Fd']*k_Fon # F protein off-binding rate
        k_Eon = par_dict['k_Eon'] # E protein on-binding rate
        k_Eoff = par_dict['k_Ed']*k_Eon # E protein off-binding rate
        P_tot = par_dict['P_tot'] # Total protein concentration
        k_BI_F = par_dict['k_BI_F'] # Cortisiol permeability constant
        k_BI_E = par_dict['k_BI_E'] # Cortisone permeability constant
        m_a = par_dict['m_a'] # Hill coefficient for ACTH-driven CORT production
        m_f = par_dict['m_f'] # Hill coefficient for CORT feedback
        V_f_i = par_dict['V_f_i'] # Max. cortisol to cortisone rate in ISF
        V_e_i = par_dict['V_e_i'] # Max. cortisone to cortisol rate in ISF
        V_B = par_dict['V_B'] # Vascular distribution volume
        V_I = par_dict['V_I'] # ISF distribution volume
        tau = par_dict['tau'] # Feedback delay from CORT to ACTH
        alpha = par_dict['alpha'] # Maximal rate of ACTH-induced CORT production

        # CRH parameters
        lambda_a = par_dict['lambda_a'] # Baseline amplitude of CRH drive
        lambda_s = par_dict['lambda_s'] # Circadian modulation strength
        t_s = par_dict['t_s'] # Circadian phase shift
        sigma = par_dict['sigma'] # Asymmetry of circadian drive

        lags = [tau]
        p = (gamma_a, gamma_f_b, gamma_f_i, gamma_e_b, gamma_e_i, K_a, K_f, K_mfI, K_meI, k_Fon, k_Foff, k_Eon, 
             k_Eoff, P_tot, k_BI_F, k_BI_E, m_a, m_f, V_f_i, V_e_i, V_B, V_I, tau, alpha, lambda_a, lambda_s, t_s, sigma)
        
        # Define DDE problem and solve
        try:
            result = jl.solve_dde_fast(
                self.base_prob, p, lags, self.alg,
                self.reltol, self.abstol, self.truncate_idx + 1
            )
        except JuliaError:
            result = np.full((len(self.times) - self.truncate_idx, len(self.init_conds)), 5000)
        result = np.asarray(result)

        if fitting:
            # Find nearest indices
            indices = np.searchsorted(self.times_fitting, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True) and (reject == True):
            if fitting:
                prop_day = (times[-1]-times[0])/day_len
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=times, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=times)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
            else:
                prop_day = 1
                if fail_flags:
                    return self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)
                else:
                    if (self.reject_parameter_combination(result, prop_day, times=self.times_fitting, fail_flags=fail_flags)):
                        return np.full((len(result), np.shape(result)[1]), 5000)
        return result

    def n_outputs(self):
        return 7

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return Model6Boundaries(lowerbounds, upperbounds)

    ## Function to reject parameter combination if number of peaks are outside a plausible range
    # Or if the ratio of free cortisol to total cortisol exceeds 0.2
    # Or if the ratio of free cortisone to total cortisone exceeds 0.4
    # Or if the min time between peaks is less than 1hr
    # Or if the max time between peaks is more than 8hrs
    def reject_parameter_combination(self, result, prop_day, times, fail_flags=False):
        lower_bound, upper_bound = self.signal_range
        total_CORT = result[:, 1]+result[:, 3]
        total_cortisone = result[:, 2]+result[:, 4]
        signals_ACTH, _ = scipy_signal.find_peaks(result[:, 0])
        signals_CORT, _ = scipy_signal.find_peaks(total_CORT)
        signals_cortisone, _ = scipy_signal.find_peaks(total_cortisone)
        signal_times_CORT = times[signals_CORT]
        signal_times_cortisone = times[signals_cortisone]
        if len(signal_times_CORT)>0:
            period_CORT = np.append(np.diff(signal_times_CORT), day_len-signal_times_CORT[-1]+signal_times_CORT[0])
        if len(signal_times_cortisone)>0:
            period_cortisone = np.append(np.diff(signal_times_cortisone), day_len-signal_times_cortisone[-1]+signal_times_cortisone[0])
        if fail_flags:
            fail_flags_dict = {'CORT_peaks': False, 'ACTH_peaks': False, 'cortisone_peaks': False,
                                'CORT_ratio': False, 'cortisone_ratio': False, 'CORT_period_min': False, 
                                'CORT_period_max': False, 'cortisone_period_min': False, 'cortisone_period_max': False,
                                'CORT_max': False, 'cortisone_max': False, 'ACTH_max': False}
            if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
                fail_flags_dict['CORT_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
                fail_flags_dict['ACTH_peaks'] = True
            if not (int(prop_day*lower_bound) <= len(signals_cortisone) <= int(prop_day*upper_bound)):
                fail_flags_dict['cortisone_peaks'] = True
            if (result[:, 1]/total_CORT).max() > 0.2:
                fail_flags_dict['CORT_ratio'] = True
            if (result[:, 2]/total_cortisone).max() > 0.4:
                fail_flags_dict['cortisone_ratio'] = True
            if len(signal_times_CORT)>0:
                if min(period_CORT) < 60:
                    fail_flags_dict['CORT_period_min'] = True
                if max(period_CORT) > 480:
                    fail_flags_dict['CORT_period_max'] = True
            else:
                fail_flags_dict['CORT_period_min'] = True
                fail_flags_dict['CORT_period_max'] = True
            if len(signal_times_cortisone)>0:
                if min(period_cortisone) < 60:
                    fail_flags_dict['cortisone_period_min'] = True
                if max(period_cortisone) > 480:
                    fail_flags_dict['cortisone_period_max'] = True
            else:
                fail_flags_dict['cortisone_period_min'] = True
                fail_flags_dict['cortisone_period_max'] = True
            if max(total_CORT) > 500:
                fail_flags_dict['CORT_max'] = True
            if max(total_cortisone) > 100:
                fail_flags_dict['cortisone_max'] = True
            if max(result[:, 0]) > 50:
                fail_flags_dict['ACTH_max'] = True
            return fail_flags_dict
        if not (int(prop_day*lower_bound) <= len(signals_CORT) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_ACTH) <= int(prop_day*upper_bound)):
            return True
        elif not (int(prop_day*lower_bound) <= len(signals_cortisone) <= int(prop_day*upper_bound)):
            return True
        elif (result[:, 1]/total_CORT).max() > 0.2 or (result[:, 2]/total_cortisone).max() > 0.4:
            return True
        elif min(period_CORT) < 60 or max(period_CORT) > 480 or min(period_cortisone) < 60 or max(period_cortisone) > 480:
            return True
        return False

class HPAModelCRHSupp(pints.ForwardModel):
    def __init__(self,
                 parameters,
                 fixed_pars,
                 times,
                 signal_range = (5,14),
                 num_days=6,
                 days_to_keep=1,
                 step=0.1,
                 reject=True):
        self.num_days = num_days
        self.days_to_keep = days_to_keep
        self.step = step
        self.signal_range = signal_range
        self.reject = reject
        self.n_parameters_value = len(parameters)
        self.parameters = parameters
        self.param_keys = list(self.parameters.keys())
        self.fixed_pars = fixed_pars
        self.all_pars = list(parameters.keys()) + list(fixed_pars.keys())
        self.times = times
        self.length_model = day_len
        self.parameter_boundaries = PARAMETER_BOUNDARIES.copy()

    def crh(self, t, t_s=None, lambda_a=None, lambda_s=None, sigma=None, T_c=day_len, symmetric=False):
            if symmetric:
                return 70*math.cos(2*math.pi*(t/T_c)) + 75
    
            def _resolve(name, value):
                if value is not None:
                    return value
                if name in self.parameters:
                    return self.parameters[name]
                if name in self.fixed_pars:
                    return self.fixed_pars[name]
                raise KeyError(f"CRH parameter '{name}' is missing")
    
            t_s = _resolve('t_s', t_s)
            lambda_a = _resolve('lambda_a', lambda_a)
            lambda_s = _resolve('lambda_s', lambda_s)
            sigma = _resolve('sigma', sigma)
    
            return lambda_a * math.exp(
                lambda_s * math.cos(2*math.pi * ((t - t_s) / T_c)
                                    + sigma * math.cos(2*math.pi * ((t - t_s) / T_c)))
            )

    def simulate(self, parameters, times, fitting=True):
        
        # Assign parameters
        for i, key in enumerate(self.param_keys):
            self.parameters[key] = parameters[i]

        par_dict = {}
        for par in self.all_pars:
            if par in self.parameters:
                par_dict[par] = self.parameters[par]
            elif par in self.fixed_pars:
                par_dict[par] = self.fixed_pars[par]

        K_a = par_dict['K_a']
        K_c = par_dict['K_c']
        K_h = par_dict['K_h']
        alpha = par_dict['alpha']
        tau_a = par_dict['tau_a']
        tau_h = par_dict['tau_h']
        lambda_s = par_dict['lambda_s']
        lambda_a = par_dict['lambda_a']
        t_s = par_dict['t_s']
        m_a = par_dict['m_a']
        m_c = par_dict['m_c']
        m_h = par_dict['m_h']
        sigma = par_dict['sigma']
        gamma_a = par_dict['gamma_a']
        gamma_c = par_dict['gamma_c']
        gamma_h = par_dict['gamma_h']

        # Define the DDE model
        def model(Y, t):
            A, C, H = Y(t)
            C_delay_a = Y(t - tau_a)[1]
            C_delay_h = Y(t - tau_h)[1]

            dAdt = -gamma_a*A + ((K_c**m_a)*H)/(K_c**m_a+C_delay_a**m_a)
            dCdt = -gamma_c*C + alpha*((A**m_c)/(K_a**m_c + A**m_c))
            dHdt = -gamma_h*H + ((K_h**m_h)*self.crh(t, t_s, lambda_a, lambda_s, sigma))/(K_h**m_h + C_delay_h**m_h)

            return [dAdt, dCdt, dHdt]

        # Define initial conditions
        def initial_conditions(t):
            return [5, 400, 300]
        
        # Run the simulation     
        result = ddeint(model, initial_conditions, self.times)

        # Truncate to specified range
        result = result[int((self.length_model/self.step)*(self.num_days-self.days_to_keep)):]

        if fitting:
            # Find nearest indices
            indices = np.searchsorted(self.times, times)

            # Pull the filtered values
            filtered_output = result[indices]
            result = filtered_output

        if (self.reject == True):
            if (self.reject_parameter_combination(result)):
                return np.full((len(result), np.shape(result)[1]), 5000)

        return result

    def n_outputs(self):
        return 3

    def n_times(self):
        return self.length_model*self.num_days

    def n_parameters(self):
        return self.n_parameters_value

    def get_and_create_boundaries(self):
        lowerbounds = []
        upperbounds = []

        for item in self.parameters.keys():
            lowerbound, upperbound = self.parameter_boundaries.get(item, (None, None))
            if lowerbound is None or upperbound is None: 
                print(f'{item} has no defined bounds. Setting to default (0, 1000)')
                lowerbound, upperbound = (0, 1000)
            
            lowerbounds.append(lowerbound)
            upperbounds.append(upperbound)
        
        return pints.RectangularBoundaries(lowerbounds, upperbounds)

    # Function to reject parameter combination if number of peaks are outside a plausible range
    def reject_parameter_combination(self, result): 
        for i in range(result.shape[1]):
            signals, _ = scipy_signal.find_peaks(result[:, i])
            number_of_signals = len(signals)

            lower_bound, upper_bound = self.signal_range

            if not (lower_bound <= number_of_signals <= upper_bound): 
                return True
        
        return False
