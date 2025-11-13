
import os, random, torch, matplotlib.pyplot as plt
import numpy as np
from tqdm import trange
import matplotlib.pyplot as plt
import pickle
import warnings
import argparse
import math 
from copy import deepcopy
from classifiers import MyClassifier  
from classifiers_ensemble import MyClassifierEnsemble
from load_dataset import load_dataset_with_drift 
from river import drift
from my_ddms.ddm import DDM as MyDDM 
from my_ddms.eddm import EDDM as MyEDDM
from my_ddms.kswin import KSWIN as MyKSWIN
from my_ddms.hddma import HDDM_A as MyHDDMA
from my_ddms.hddmw import HDDM_W as MyHDDMW
from my_ddms.ph import PageHinkley as MyPH
from my_ddms.ei_detector import EIKMEANS as MyEI
def parse_arguments():
    
    parser = argparse.ArgumentParser(description="Adaptive Drift Detection and Model Selection (ADDMS - Class Implementation, Simplified Version)")
    
    parser.add_argument('--ddm_name', type=str, default='PH', help='Drift detector name (e.g., DDM, EDDM, KSWIN, PH, HDDM_W, HDDM_A)')
    parser.add_argument('--dataset', type=str, default='sea0', help='Dataset name')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--classifier_name', type=str, default='GNB', help='Classifier type (e.g., GNB, hoeffding, DNN, ResNet)')
    parser.add_argument('--optimizer_type', type=str, default='Adam', help='DNN/ResNet optimizer')
    parser.add_argument('--evaluation_interval_n', type=int, default=3, help='Number of chunks for model comparison (N)')
    parser.add_argument('--adjustment_factor', type=float, default=1.00, help='useless parameter')
    parser.add_argument('--continual', type=str, default='True', help='Whether to enable incremental learning (True/False)')
    parser.add_argument('--ensemble', type=str, default='False', help='Whether to enable ensemble learning (True/False)')
    parser.add_argument('--threshold', type=float, default=-5, help='Initial threshold for PUDD')
    args = parser.parse_args()
    args.continual = args.continual.lower() == 'true'
    args.ensemble = args.ensemble.lower() == 'true'
    args.N = args.evaluation_interval_n
    args.ddm_name = 'PUDD' if args.ddm_name == 'EI' else args.ddm_name
    import pprint; pprint.pprint(args)
    return args
    
MIN = 0
MAX = 1
class BaselineDetectors():
    def __init__(self, ddm_name, dataset_name, warning_factor=2, drift_factor=3, delta=0.001, kswin_alpha=0.005, ph_threshold=50, PUDD_threshold=-3):
        self.ddm_name = ddm_name
        self.dataset_name = dataset_name
        
        self.current_warning_factor = warning_factor
        self.current_drift_factor = drift_factor
        self.current_delta = delta
        self.current_kswin_alpha = kswin_alpha
        self.current_ph_threshold = ph_threshold
        self.current_beta_eddm = 0.94
        self.current_alpha_eddm = 1
        self.current_PUDD_threshold = PUDD_threshold
        self._initialize_detector()
        self.inital_threshold = {
            'DDM': self.current_drift_factor,
            'EDDM': self.current_beta_eddm,
            'HDDM_W': self.current_delta,
            'HDDM_A': self.current_delta,
            'KSWIN': self.current_kswin_alpha,
            'PH': self.current_ph_threshold,
            'PUDD': self.current_PUDD_threshold
        }.get(self.ddm_name, None)
    def _initialize_detector(self):
        
        if self.ddm_name == 'DDM':
            if MyDDM is None: raise ImportError("Custom MyDDM not loaded, unable to initialize DDM detector.")
            self.detector = MyDDM(warning_threshold=self.current_warning_factor, drift_threshold=self.current_drift_factor, warm_start=200)
        elif self.ddm_name == 'EDDM': self.detector = MyEDDM(beta=self.current_beta_eddm, warm_start=200, alpha=self.current_alpha_eddm)
        elif self.ddm_name == 'HDDM_W':
            drift_conf = max(1e-9, min(1 - 1e-9, self.current_delta))
            warn_conf = max(1e-9, min(1 - 1e-9, self.current_delta * 5))
            self.detector = MyHDDMW(drift_confidence=drift_conf, warning_confidence=warn_conf)
        elif self.ddm_name == 'HDDM_A':
            drift_conf = max(1e-9, min(1 - 1e-9, self.current_delta))
            warn_conf = max(1e-9, min(1 - 1e-9, self.current_delta * 5))
            self.detector = MyHDDMA(drift_confidence=drift_conf, warning_confidence=warn_conf)
        elif self.ddm_name == 'KSWIN': self.detector = MyKSWIN(alpha=self.current_kswin_alpha)
        elif self.ddm_name == 'PH': self.detector = MyPH(threshold=self.current_ph_threshold, mode='up')
        elif self.ddm_name == 'PUDD': self.detector = MyEI(k=5)
        else: raise NotImplementedError(f"Unknown drift detector: {self.ddm_name}")
        return self
    
    def reset_detector_state(self):
        
        self._initialize_detector()
    def adjust_threshold(self, best_model_name, stats_before_drift, stats_at_drift_detection, adjustment_factor):
        
        adjustment_applied = False
        print(f"  Starting threshold adjustment... Best model: {best_model_name}")
        min_stat_before, max_stat_before, median_stat_before = stats_before_drift if stats_before_drift else (None, None, None) 
        min_stat_at, max_stat_at, median_stat_at = stats_at_drift_detection if stats_at_drift_detection else (None, None, None)
        if best_model_name == 'EDM':
            if min_stat_before is not None: 
                adjustment_applied = True
                print(f"    Adjusting threshold based on best model ('{best_model_name}') and pre-drift statistics (Min: {min_stat_before:.4f}, Max: {max_stat_before:.4f}, Median: {median_stat_before:.4f})")
                print(f"    Result: EDM optimal. Increasing sensitivity (factor: {adjustment_factor:.2f}).")
                if self.ddm_name == 'DDM':
                    self.current_drift_factor = median_stat_before
                    print(f"      DDM: New drift threshold DF={self.current_drift_factor:.3f}"); 
                elif self.ddm_name == 'EDDM':
                    self.current_beta_eddm = median_stat_before 
                    print(f"      EDDM: New Beta = {self.current_beta_eddm:.3f}"); 
                elif self.ddm_name == 'HDDM_A':
                    self.current_delta = median_stat_before
                    print(f"      HDDM_A: New Delta = {self.current_delta:.6f}"); 
                elif self.ddm_name == 'HDDM_W':
                    self.current_delta = median_stat_before
                    print(f"      HDDM_W: New Delta = {self.current_delta:.6f}"); 
                elif self.ddm_name == 'KSWIN': 
                    self.current_kswin_alpha = median_stat_before
                    print(f"      {self.ddm_name}: New Alpha = {self.current_kswin_alpha:.6f}"); 
                elif self.ddm_name == 'PH': 
                    target_ph_threshold = median_stat_before
                    self.current_ph_threshold = target_ph_threshold
                    print(f"      {self.ddm_name}: New Threshold = {self.current_ph_threshold:.2f}"); 
                elif self.ddm_name == 'PUDD':
                    self.current_PUDD_threshold = median_stat_before
                    print(f"      PUDD: New Threshold = {self.current_PUDD_threshold:.2f}"); 
                else: print(f"      {self.ddm_name}: Adjustment logic for increasing sensitivity not defined.")
            else:
                print("    Pre-drift statistics missing. Cannot adjust based on EDM.")
        elif best_model_name == 'PM':
            if max_stat_at is not None: 
                adjustment_applied = True
                print(f"    Adjusting threshold based on best model ('{best_model_name}') and drift detection statistics (Min: {min_stat_at:.4f}, Max: {max_stat_at:.4f})")
                print(f"    Result: PM optimal. Decreasing sensitivity (factor: {adjustment_factor:.2f}).")
                if self.ddm_name == 'DDM':
                    self.current_drift_factor = max_stat_at * adjustment_factor
                    print(f"      DDM: New drift threshold DF={self.current_drift_factor:.3f}"); 
                elif self.ddm_name == 'EDDM':
                    self.current_beta_eddm = min_stat_at / adjustment_factor
                    print(f"      EDDM: New Beta = {self.current_beta_eddm:.3f}"); 
                elif self.ddm_name == 'HDDM_A':
                    self.current_delta = max(1e-100,min_stat_at * adjustment_factor)
                    print(f"      HDDM_A: New Delta = {self.current_delta:.6f}"); 
                elif self.ddm_name == 'HDDM_W':
                    self.current_delta = max(1e-100,min_stat_at * adjustment_factor)
                    print(f"      HDDM_W: New Delta = {self.current_delta:.6f}"); 
                elif self.ddm_name == 'KSWIN': 
                    self.current_kswin_alpha = min_stat_at / adjustment_factor
                    print(f"      {self.ddm_name}: New Alpha = {self.current_kswin_alpha:.6f}"); 
                elif self.ddm_name == 'PH': 
                    self.current_ph_threshold = max_stat_at * adjustment_factor; 
                    print(f"      {self.ddm_name}: New Threshold = {self.current_ph_threshold:.2f}"); 
                elif self.ddm_name == 'PUDD':
                    self.current_PUDD_threshold = min_stat_at * adjustment_factor; 
                    print(f"      PUDD: New Threshold = {self.current_PUDD_threshold:.2f}"); 
                else: print(f"      {self.ddm_name}: Adjustment logic for decreasing sensitivity not defined.")
            else:
                 print(f"    Drift detection moment statistics missing. Cannot adjust based on PM.")
        elif best_model_name == 'RDM': print("    Result: RDM optimal. Maintaining current sensitivity."); adjustment_applied = False
        if adjustment_applied:
            print("    Reinitializing detector with adjusted parameters...");
            if self.ddm_name == 'DDM':
                self.detector.drift_threshold = self.current_drift_factor
            elif self.ddm_name == 'EDDM':
                self.detector.beta = self.current_beta_eddm
                self.detector.alpha = self.current_alpha_eddm
            elif self.ddm_name == 'HDDM_W':
                drift_conf = max(1e-9, min(1 - 1e-9, self.current_delta))
                warn_conf = max(1e-9, min(1 - 1e-9, self.current_delta * 5))
                self.detector.drift_confidence = drift_conf
                self.detector.warning_confidence = warn_conf
            elif self.ddm_name == 'HDDM_A':
                drift_conf = max(1e-9, min(1 - 1e-9, self.current_delta))
                warn_conf = max(1e-9, min(1 - 1e-9, self.current_delta * 5))
                self.detector.drift_confidence = drift_conf
                self.detector.warning_confidence = warn_conf
            elif self.ddm_name == 'KSWIN': 
                self.detector.alpha = self.current_kswin_alpha
            elif self.ddm_name == 'PH': 
                self.detector.threshold = self.current_ph_threshold
            elif self.ddm_name == 'PUDD': 
                pass 
        else:
            print("    Detector parameters remain unchanged.")
            
        return self
    def check_drift_classifier(self, performance_indicators, chunk_index):
        
        drift_detected_in_chunk = False
        statistics_in_chunk = []
        drift_point_index_within_chunk = -1
        warning_detected_in_chunk = False
        for i, x in enumerate(performance_indicators):
            input_val = int(x == 1)
            stat_value = self.detector.update(input_val)
            if stat_value is not None and stat_value != -1:
                statistics_in_chunk.append(stat_value)
            if self.ddm_name in ['DDM', 'EDDM', 'HDDM_W', 'HDDM_A']:
                if self.detector.warning_detected:
                    warning_detected_in_chunk = True
                
            if self.detector.drift_detected:
                drift_detected_in_chunk = True
                warning_detected_in_chunk = False
                drift_point_index_within_chunk = i
                
        min_stat_chunk, max_stat_chunk, median_stat_chunk = (min(statistics_in_chunk), max(statistics_in_chunk), np.median(statistics_in_chunk)) if statistics_in_chunk else (None, None, None)
        return drift_detected_in_chunk, warning_detected_in_chunk, (min_stat_chunk, max_stat_chunk, median_stat_chunk)
    def check_drift_PUDD(self):
        pvalues  = self.detector.compute_pvalue(self.dataset_name)
        pvalues = [np.log10(pvalue + 1e-100) for pvalue in pvalues]
        min_pvalue, max_pvalue, median_pvalue = (min(pvalues), max(pvalues), np.median(pvalues)) if pvalues else (None, None, None)
    
        if min_pvalue is not None:
            if min_pvalue < self.current_PUDD_threshold:
                return True, False, (min_pvalue, max_pvalue, median_pvalue)
            else:
                return False, False, (min_pvalue, max_pvalue, median_pvalue)
        else:
            raise ValueError("pvalue is None, please check the data")
    
    
    def check_drift(self, performance_indicators, chunk_index):
        if self.ddm_name != 'PUDD':
            return self.check_drift_classifier(performance_indicators, chunk_index)
        else:
            return self.check_drift_PUDD()
def setup_environment(seed):
    
    os.makedirs('results', exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Environment setup complete, random seed: {seed}, device: {device}")
    return device
def load_data(name, seed):
    
    print(f"Loading dataset: {name}")
    
    X, Y, n_chunks_loaded = load_dataset_with_drift(name, seed=seed)
    chunk_size = X.shape[1]
    n_features = X.shape[-1]
    n_chunks_to_process = n_chunks_loaded
    print(f"Data loading complete: {n_chunks_to_process} chunks, Chunk size: {chunk_size}, Features: {n_features}")
    return X, Y, n_chunks_to_process, chunk_size, n_features
class ADDMS:
    def __init__(self, args, X, Y, n_chunks_to_process, chunk_size, n_features):
        self.args = args
        self.X = X
        self.Y = Y
        self.n_chunks_to_process = n_chunks_to_process
        self.chunk_size = chunk_size
        self.n_features = n_features
        
        self.prediction_model = None
        self.drift_detector = None
        self.active_models = {}
        self.active_ddms = {}
        self.comparison_mode = False
        self.comparison_steps_left = 0
        self.comparison_performance = {}
        self.drift_history = []
        self.overall_accuracy = []
        self.all_statistics = {}
        self.stats_before_drift = None
        self.stats_at_drift_detection = None
        
        self.start_chunk = 1
        self.initial_acc = 0.0
        self.last_comparison_step_accuracies = {} 
        self.processed_step = 0
        self._initialize_system()
    def _initialize_system(self):
        
        print("Initializing prediction model (PM)...")
        Y_flat = self.Y.reshape(-1)
        if self.args.dataset != 'cifar10':
            num_classes = len(np.unique(Y_flat))
        else:
            num_classes = 10
        if num_classes <= 1 and len(Y_flat) > 0:
             print(f"Warning: Only {num_classes} classes found in data.") 
        self.initial_acc = 1.0 / num_classes if num_classes > 0 else 0.0
        print(f"Number of classes: {num_classes}, initial accuracy estimate: {self.initial_acc:.4f}")
        if self.args.ensemble:
            self.prediction_model = MyClassifierEnsemble(classifier_type=self.args.classifier_name,
                                            optimizer_type=self.args.optimizer_type,
                                            dataset_name=self.args.dataset,
                                            first_x=self.X[0],
                                            first_y=self.Y[0],
                                            totaly=self.Y)
        else:
            self.prediction_model = MyClassifier(classifier_type=self.args.classifier_name,
                                            optimizer_type=self.args.optimizer_type,
                                            dataset_name=self.args.dataset,
                                            first_x=self.X[0],
                                            first_y=self.Y[0],
                                            totaly=self.Y,
                                            totalx=self.X)
        print("Initializing drift detector (DD)...")
        self.drift_detector = BaselineDetectors(ddm_name=self.args.ddm_name, dataset_name=self.args.dataset, PUDD_threshold=self.args.threshold)
        self.start_chunk = 1
        print(f"System initialization complete.")
    def _process_normal_chunk(self, chunk_index, X_chunk, Y_chunk):
        """
        Process a normal chunk (removed try/except and isnan checks).
        """
        
        _, current_chunk_accuracy, residuals, correct, wrong_predictions = self.prediction_model.predict(X_chunk, Y_chunk)
        if self.args.ddm_name == 'PUDD':
            self.drift_detector.detector.accs.append(current_chunk_accuracy)
            self.drift_detector.detector.residuals_chunks.append(residuals)
            self.drift_detector.detector.correct_pred.append(correct)        
        print(f'                prediction model accuracy at time {chunk_index}: {current_chunk_accuracy:.4f}')
        
        performance_indicators = wrong_predictions.astype(int)
        drift_detected, warning_detected, chunk_stats = self.drift_detector.check_drift(performance_indicators, chunk_index)
        self.all_statistics[chunk_index] = chunk_stats
        
        if self.args.continual:
            
                
                
            
                
            self.prediction_model.train(X_chunk, Y_chunk, self.Y)
        return current_chunk_accuracy, drift_detected, warning_detected, chunk_stats
    def _process_comparison_chunk(self, chunk_index, X_chunk, Y_chunk):
        print(f"\n--- Chunk {chunk_index}: Model comparison phase - Step {self.args.N - self.comparison_steps_left + 1}/{self.args.N} ---")
        current_step_accuracies = {}
        models_to_process = list(self.active_models.keys())
        test_statistics = {}
        for model_name in models_to_process:
            model = self.active_models[model_name]
            
            _, acc, residuals, correct, wrong_predictions = model.predict(X_chunk, Y_chunk)
            if self.args.ddm_name == 'PUDD':
                self.active_ddms[model_name].detector.accs.append(acc)
                self.active_ddms[model_name].detector.residuals_chunks.append(residuals)
                self.active_ddms[model_name].detector.correct_pred.append(correct)
            current_step_accuracies[model_name] = acc
            self.comparison_performance[model_name].append(acc)
            print(f"  Model {model_name} test accuracy: {acc:.4f}") 
                
            drift_detected, warning_detected, chunk_stats = self.active_ddms[model_name].check_drift(wrong_predictions, chunk_index)
            print(f"      Comparison phase: Model {model_name} chunk_stats at Chunk {chunk_index} = {chunk_stats}")
            if drift_detected:
                if self.args.ensemble:
                    self.active_models[model_name].reset_model(classifier_type=self.args.classifier_name, x=X_chunk, y=Y_chunk)
                    self.active_models[model_name].train(X_chunk, Y_chunk, self.Y, epochs=100)
                    
                    
                    
                elif self.args.classifier_name == 'resnet18':
                    
                    self.active_models[model_name].finetune(X_chunk, Y_chunk, self.Y)
                else:
                    model.initialize_classifier(X_chunk, Y_chunk, self.Y)
                self.active_ddms[model_name].detector._reset()
                print(f"      Comparison phase: Model {model_name} detected drift at end of Chunk {chunk_index}, reinitializing model.")
            elif self.args.continual:
                model.train(X_chunk, Y_chunk, totaly=self.Y)
            test_statistics[model_name] = chunk_stats
        self.comparison_steps_left -= 1
        self.processed_step += 1
        return current_step_accuracies, test_statistics
    def _finalize_comparison(self, chunk_index, current_step_accuracies):
        print(f"\n--- Chunk {chunk_index}: Model comparison complete ---")
        avg_performance = {}
        avg_performance2 = {}
        valid_models_in_comparison = list(self.comparison_performance.keys())
        
        for name in valid_models_in_comparison:
            perf_list = self.comparison_performance.get(name, [])
            
            avg_performance[name] = np.nanmean(perf_list) if perf_list else -np.inf 
        
        valid_avg_performance = {k: v for k, v in avg_performance.items() if v != -np.inf and not math.isnan(v)}
        if not valid_avg_performance:
             
             print("  Warning: All model average performances invalid, falling back to PM selection.")
             best_model_name = 'PM'
        else:
             best_model_name = max(valid_avg_performance, key=valid_avg_performance.get)
            
        best_model_instance = self.active_models.get(best_model_name) 
        
        best_model_current_acc = current_step_accuracies.get(best_model_name, np.nan) 
        for name in avg_performance:
            avg_acc = avg_performance[name]
            print(f"    {name}: {avg_acc:.4f}" if avg_acc != -np.inf and not math.isnan(avg_acc) else f"    {name}: N/A")
        print(f"  Best model (average): {best_model_name}")
        print(f"  Best model ('{best_model_name}') accuracy at current Chunk {chunk_index}: {best_model_current_acc:.4f}") 
        
        self.drift_detector = self.active_ddms[best_model_name].adjust_threshold(
            best_model_name,
            self.stats_before_drift,
            self.stats_at_drift_detection,
            self.args.adjustment_factor
        )
        
        if self.args.ddm_name == 'PUDD':
            if round(self.drift_detector.current_PUDD_threshold) == -100 or round(self.drift_detector.current_PUDD_threshold) == 0:
                self.drift_detector.current_PUDD_threshold = self.active_ddms['RDM'].current_PUDD_threshold
                print("  Warning: Attempted to adjust detector threshold to -100 or 0, which may be unreasonable. Therefore, detector threshold will be set to RDM threshold")
        elif self.args.ddm_name == 'KSWIN':
            if round(self.drift_detector.current_kswin_alpha, 100) == 0 or round(self.drift_detector.current_kswin_alpha, 10) == 1:
                self.drift_detector.current_kswin_alpha = self.active_ddms['RDM'].current_kswin_alpha
                self.drift_detector.detector.alpha = self.drift_detector.current_kswin_alpha
                print("  Warning: Attempted to adjust detector threshold to 0 or 1, which may be unreasonable. Therefore, detector threshold will be set to RDM threshold")
        
        
        if best_model_instance is None and best_model_name == 'PM':
             new_prediction_model = self.prediction_model 
             print(f"  Selected '{best_model_name}' (fallback) as new prediction model.")
        elif best_model_instance:
             new_prediction_model = best_model_instance
             print(f"  Selected '{best_model_name}' as new prediction model.")
        else:
            
            print(f"  **Error**: Cannot find instance of best model '{best_model_name}'! Maintaining current PM.")
            new_prediction_model = self.prediction_model
            best_model_name = 'PM' 
            best_model_current_acc = current_step_accuracies.get('PM', np.nan)
        
        self.comparison_mode = False
        self.active_models = {}
        self.processed_step = 0
        self.comparison_performance = {}
        self.stats_before_drift = None
        self.stats_at_drift_detection = None
        self.comparison_steps_left = 0
        
        
        return new_prediction_model, best_model_current_acc, best_model_name
    def _initiate_drift_response(self, chunk_index, chunk_stats_at_drift, warning_detected_at_chunk_index, acc_current):
        print(f"\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print(f"!!! Drift detected at end of Chunk {chunk_index}! Detector: {self.args.ddm_name}")
        min_s, max_s, median_s = chunk_stats_at_drift
        print(f"!!! Statistics in this Chunk ({chunk_index}): Min={min_s:.4f}, Max={max_s:.4f}" if min_s is not None else f"!!! Statistics in this Chunk ({chunk_index}): N/A")
        print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        self.drift_history.append(chunk_index)
        self.stats_before_drift = self.all_statistics.get(chunk_index - 1, None)
        self.stats_at_drift_detection = chunk_stats_at_drift
        print(f"  Stored pre-drift statistics from Chunk {chunk_index - 1}: {self.stats_before_drift}")
        print(f"  Stored drift-time statistics from Chunk {chunk_index}: {self.stats_at_drift_detection}")
        self.comparison_mode = True
        self.comparison_steps_left = self.args.N
        self.comparison_performance = {}
        self.active_models = {}
        self.active_ddms = {}
        
        print(f"  - Candidate PM: Continue using current model instance.")
        self.active_models['PM'] = self.prediction_model
        self.active_ddms['PM'] = deepcopy(self.drift_detector)
        
        if self.stats_at_drift_detection is not None and self.stats_at_drift_detection[MIN] is not None:
            if self.args.ddm_name == 'EDDM':
                self.active_ddms['PM'].detector.beta = self.stats_at_drift_detection[MIN]
            elif self.args.ddm_name == 'DDM':
                self.active_ddms['PM'].detector.drift_threshold = self.stats_at_drift_detection[MAX]
            elif self.args.ddm_name == 'KSWIN':
                self.active_ddms['PM'].detector.alpha = self.stats_at_drift_detection[MIN]
            elif self.args.ddm_name == 'PH':
                self.active_ddms['PM'].detector.threshold = self.stats_at_drift_detection[MAX]
            elif self.args.ddm_name == 'HDDM_A':
                self.active_ddms['PM'].detector.drift_confidence = max(1e-100,self.stats_at_drift_detection[MIN])
            elif self.args.ddm_name == 'HDDM_W':
                self.active_ddms['PM'].detector.drift_confidence = max(1e-100,self.stats_at_drift_detection[MIN])
            elif self.args.ddm_name == 'PUDD':
                self.active_ddms['PM'].current_PUDD_threshold = self.stats_at_drift_detection[MIN]
            else:
                raise ValueError(f"PM setup error, code for this part not written yet: {self.args.ddm_name}")
        self.comparison_performance['PM'] = [acc_current]
        print(f"  - Candidate RDM: Creating new reset model...")
        warning_detected_at_chunk_index = chunk_index
        if warning_detected_at_chunk_index == -1:
            init_x = self.X[chunk_index] 
            init_y = self.Y[chunk_index] 
        else:
            if self.args.dataset == 'cifar10':
                init_x = self.X[warning_detected_at_chunk_index:chunk_index+1].reshape((-1, 3, 32, 32))
                init_y = self.Y[warning_detected_at_chunk_index:chunk_index+1].reshape((-1))
                print(f'init x sum = {init_x.sum()}')
            else:
                init_x = self.X[warning_detected_at_chunk_index:chunk_index+1].reshape(-1, self.n_features)
                init_y = self.Y[warning_detected_at_chunk_index:chunk_index+1].reshape(-1)
        if self.args.ensemble:
            candidate_rdm = deepcopy(self.prediction_model)
            candidate_rdm.reset_model(classifier_type=self.args.classifier_name, x=init_x, y=init_y)
            candidate_rdm.train(init_x, init_y, self.Y, epochs=100)
        elif self.args.classifier_name == 'resnet18':
            candidate_rdm = deepcopy(self.prediction_model)
            candidate_rdm.finetune(init_x, init_y, self.Y)
        else:   
            candidate_rdm = MyClassifier(classifier_type=self.args.classifier_name,
                                     optimizer_type=self.args.optimizer_type,
                                     dataset_name=self.args.dataset,
                                     first_x=init_x,
                                     first_y=init_y,
                                     totaly=self.Y)
        self.active_models['RDM'] = candidate_rdm
        self.active_ddms['RDM'] = deepcopy(self.drift_detector)._initialize_detector()
        self.comparison_performance['RDM'] = [acc_current]
        
        if self.stats_before_drift is not None and self.stats_before_drift[0] is not None:
            edm_pretrain_chunk_index = chunk_index - 1 
            print(f"  - Candidate EDM: Creating new model and attempting to pretrain from chunk {edm_pretrain_chunk_index}...")
            
            if warning_detected_at_chunk_index == -1 or warning_detected_at_chunk_index >= edm_pretrain_chunk_index:
                init_x = self.X[edm_pretrain_chunk_index]
                init_y = self.Y[edm_pretrain_chunk_index]
            elif warning_detected_at_chunk_index < edm_pretrain_chunk_index:
                init_x = self.X[warning_detected_at_chunk_index:edm_pretrain_chunk_index+1].reshape(-1, self.n_features)
                init_y = self.Y[warning_detected_at_chunk_index:edm_pretrain_chunk_index+1].reshape(-1)
            if self.args.ensemble:
                self.active_models['EDM'] = deepcopy(self.prediction_model)
                self.active_models['EDM'].reset_model(classifier_type=self.args.classifier_name, x=init_x, y=init_y)
                self.active_models['EDM'].train(init_x, init_y, self.Y, epochs=100)
                if self.args.dataset == 'airline':
                    self.active_models['EDM'].reset_lr()
            elif self.args.classifier_name == 'resnet18':
                self.active_models['EDM'] = deepcopy(self.prediction_model)
                
                self.active_models['EDM'].finetune(init_x, init_y, self.Y)
            else:
                self.active_models['EDM'] = MyClassifier(classifier_type=self.args.classifier_name,
                                         optimizer_type=self.args.optimizer_type,
                                         dataset_name=self.args.dataset,
                                         first_x=init_x,
                                         first_y=init_y,
                                         totaly=self.Y)
                
            self.active_ddms['EDM'] = deepcopy(self.drift_detector)._initialize_detector()
            if self.args.ddm_name == 'EDDM':
                self.active_ddms['EDM'].current_beta_eddm = self.stats_before_drift[MIN]
            elif self.args.ddm_name == 'DDM':
                self.active_ddms['EDM'].current_drift_factor = self.stats_before_drift[MAX]
            elif self.args.ddm_name == 'KSWIN':
                self.active_ddms['EDM'].current_kswin_alpha = self.stats_before_drift[MIN]
            elif self.args.ddm_name == 'PH':
                self.active_ddms['EDM'].current_ph_threshold = self.stats_before_drift[MAX]
            elif self.args.ddm_name == 'HDDM_A':
                self.active_ddms['EDM'].current_drift_confidence = max(1e-100,self.stats_before_drift[MIN])
            elif self.args.ddm_name == 'HDDM_W':
                self.active_ddms['EDM'].current_drift_confidence = max(1e-100,self.stats_before_drift[MIN])
            elif self.args.ddm_name == 'PUDD':
                self.active_ddms['EDM'].current_PUDD_threshold = self.stats_before_drift[MIN]
            else:
                raise ValueError(f"EDM setup error, code for this part not written yet: {self.args.ddm_name}")
            _, acc, _, _, wrong_predictions = self.active_models['EDM'].predict(self.X[chunk_index], self.Y[chunk_index])
            self.comparison_performance['EDM'] = [acc]
            drift_detected, warning_detected, chunk_stats = self.active_ddms['EDM'].check_drift(wrong_predictions, chunk_index)
            if drift_detected:
                print(f'EDM drift detected at chunk {chunk_index}')
                if self.args.ensemble:
                    self.active_models['EDM'] = deepcopy(self.prediction_model)
                    self.active_models['EDM'].reset_model(classifier_type=self.args.classifier_name, x=self.X[chunk_index], y=self.Y[chunk_index])
                    self.active_models['EDM'].train(self.X[chunk_index], self.Y[chunk_index], self.Y, epochs=100)
                elif self.args.classifier_name == 'resnet18':
                    self.active_models['EDM'] = deepcopy(self.prediction_model)
                    
                    self.active_models['EDM'].finetune(self.X[chunk_index], self.Y[chunk_index], self.Y)
                else:
                    self.active_models['EDM'] = MyClassifier(classifier_type=self.args.classifier_name,
                                         optimizer_type=self.args.optimizer_type,
                                         dataset_name=self.args.dataset,
                                         first_x=self.X[chunk_index],
                                         first_y=self.Y[chunk_index],
                                         totaly=self.Y)
                self.active_ddms['EDM'] = deepcopy(self.drift_detector)._initialize_detector()
            elif self.args.continual:
                print(f"    EDM incremental pretraining range: Chunk {edm_pretrain_chunk_index}")
                self.active_models['EDM'].train(self.X[chunk_index], self.Y[chunk_index], totaly=self.Y)
                print(f"    EDM completed incremental pretraining at chunk {chunk_index}.")
            else:
                print(f"    EDM skipping incremental, only creating new model at chunk {chunk_index - 1}")
        else:
             print(f"  - Skipping EDM: Drift detected at first runtime Chunk (index {chunk_index - 1}).")
        self.last_comparison_step_accuracies = {} 
        print("  Drift detector state has been reset. Comparison will begin in the next Chunk.")
        print(f"  Current active models: {list(self.active_models.keys())}")
    def _report_and_save_results(self):
        
        print("\n--- Simulation ended ---")
        print(f"Drift detection method: {self.args.ddm_name}")
        print(f"Classifier: {self.args.classifier_name}")
        print(f"Model comparison interval N: {self.args.N}")
        print(f"Continual learning: {self.args.continual}")
        
        avg_runtime_accuracy = np.nanmean(self.overall_accuracy) if self.overall_accuracy else 0.0
        num_chunks_recorded = len(self.overall_accuracy)
        print(f"*************Average accuracy over {num_chunks_recorded} runtime Chunks: {avg_runtime_accuracy:.4f}********************")
        
    def get_threshold_by_ddm_name(self):
        if self.drift_detector.ddm_name == 'EDDM':
            return self.drift_detector.detector.beta
        elif self.drift_detector.ddm_name == 'DDM':
            return self.drift_detector.detector.drift_threshold
        elif self.drift_detector.ddm_name == 'KSWIN':
            return self.drift_detector.detector.alpha
        elif self.drift_detector.ddm_name == 'PH':
            return self.drift_detector.detector.threshold
        elif self.drift_detector.ddm_name == 'HDDM_A':
            return self.drift_detector.detector.drift_confidence
        elif self.drift_detector.ddm_name == 'HDDM_W':
            return self.drift_detector.detector.drift_confidence
        elif self.drift_detector.ddm_name == 'PUDD':
            return self.drift_detector.current_PUDD_threshold
        else:
            raise ValueError(f"Unknown DDM name: {self.drift_detector.ddm_name}")
        
    def run(self):
        
        print(f"\nStarting ADDMS algorithm (N={self.args.N}, AdjustFactor={self.args.adjustment_factor}), {self.n_chunks_to_process} chunks total (index {self.start_chunk} to {self.n_chunks_to_process - 1})...")
        
        warning_detected_at_chunk_index = -1
        for chunk_index in trange(self.start_chunk, self.n_chunks_to_process, desc="Processing Chunks", initial=self.start_chunk):
            X_chunk, Y_chunk = self.X[chunk_index], self.Y[chunk_index]
            final_accuracy_for_this_chunk = np.nan
            print(f'\n\nchunk {chunk_index} current threshold = {self.get_threshold_by_ddm_name():.4f}')
            
            if self.comparison_mode:
                
                current_step_accuracies, test_statistics = self._process_comparison_chunk(chunk_index, X_chunk, Y_chunk)
                
                if not self.last_comparison_step_accuracies: 
                    leader_from_last_step = 'RDM' 
                    print(f"  In comparison - Chunk {chunk_index} (first step): Using RDM as reporting baseline by default.")
                else:
                    
                    valid_last_accuracies = {
                        name: acc for name, acc in self.last_comparison_step_accuracies.items()
                        if acc is not None and not math.isnan(acc) 
                    }
                    if valid_last_accuracies:
                        leader_from_last_step = max(valid_last_accuracies, key=valid_last_accuracies.get)
                    else: 
                        leader_from_last_step = 'RDM' 
                        print(f"  Warning: All model accuracies invalid in previous comparison step, temporarily using PM as leader.")
                
                final_accuracy_for_this_chunk = current_step_accuracies.get(leader_from_last_step, np.nan)
                test_statistics_for_this_chunk = test_statistics.get(leader_from_last_step, np.nan)
                self.all_statistics[chunk_index] = test_statistics_for_this_chunk
                print(f"  In comparison - Chunk {chunk_index} reporting accuracy (from previous step leader '{leader_from_last_step}'): {final_accuracy_for_this_chunk:.4f}, test_statistics: {test_statistics_for_this_chunk}")
                if final_accuracy_for_this_chunk > 100000:
                    print(f"  Warning: Chunk {chunk_index} accuracy abnormally high ({final_accuracy_for_this_chunk:.4f}), possible issue.")
                
                self.last_comparison_step_accuracies = current_step_accuracies.copy() 
                
                if self.comparison_steps_left == 0:
                    
                    new_pm, acc_report_final, best_model_name_overall = self._finalize_comparison(
                        chunk_index, current_step_accuracies 
                    )
                    self.prediction_model = new_pm
                    
                    final_accuracy_for_this_chunk = acc_report_final
                    print(f"  Comparison ended, Chunk {chunk_index} final reporting Accuracy (from N-step optimal model '{best_model_name_overall}'): {final_accuracy_for_this_chunk:.4f}")
                    
                    self.last_comparison_step_accuracies = {}
            
            else: 
                acc, drift_detected, warning_detected, chunk_stats = self._process_normal_chunk(
                    chunk_index, X_chunk, Y_chunk
                )
                final_accuracy_for_this_chunk = acc 
                print(f"\n--- Chunk {chunk_index}: Normal Mode ---")
                
                print(f"  PM Accuracy: {acc:.4f}" if not math.isnan(acc) else "  PM Accuracy: NaN")
                print(f"  Drift Detected: {drift_detected}")
                print(f"  Warning Detected: {warning_detected}")
                print(f"  test stats:  max {chunk_stats[1]}, min {chunk_stats[0]}, median {chunk_stats[2]}")
                if warning_detected:
                    warning_detected_at_chunk_index = chunk_index
                
                if drift_detected:
                    self._initiate_drift_response(chunk_index, chunk_stats, warning_detected_at_chunk_index, acc)
                if not warning_detected:
                    warning_detected_at_chunk_index = -1
                    
            if final_accuracy_for_this_chunk is None:
                 print(f"Warning: Chunk {chunk_index} final accuracy is None, recording as NaN.")
                 self.overall_accuracy.append(np.nan)
            else:
                print(f'chunk {chunk_index} final accuracy: {final_accuracy_for_this_chunk}')
                self.overall_accuracy.append(final_accuracy_for_this_chunk) 
            print(f'current average accuracy: {np.mean(self.overall_accuracy):.4f}')
        
        self.overall_accuracy = self.overall_accuracy
        self._report_and_save_results()
        return np.mean(self.overall_accuracy)
def save_results_to_csv(args, all_accs):
    ddm = BaselineDetectors(ddm_name=args.ddm_name, dataset_name=args.dataset, PUDD_threshold=args.threshold)
    inital_threshold = ddm.inital_threshold
    if not os.path.exists(f'results/result_adjusted.csv'):
        with open(f'results/result_adjusted.csv', 'w') as f:
            f.write(f'dataset,classifier,ddm,N,adjust_factor,acc,std,incremental,inital_threshold,ensemble\n')
    with open(f'results/result_adjusted.csv', 'a') as f:
        f.write(f'{args.dataset},{args.classifier_name},{args.ddm_name}+adjust,{args.N},{args.adjustment_factor},{np.mean(all_accs):.4f},{np.std(all_accs):.4f},{args.continual},{inital_threshold},{args.ensemble}\n')
    print(f'mean all accs: {np.mean(all_accs):.4f}, std all accs: {np.std(all_accs):.4f}')
def main():
    
    args = parse_arguments()
    all_accs = []
    episode_num = 20
    
    for seed in trange(episode_num):
        args.seed = seed 
        
        print(f'loading data for seed {args.seed}')
        X, Y, n_chunks_to_process, chunk_size, n_features = load_data(args.dataset, args.seed)
        print(f'data loaded for seed {args.seed}')
        
        _ = setup_environment(args.seed)
        addms_runner = ADDMS(args, X, Y, n_chunks_to_process, chunk_size, n_features)
        
        acc = addms_runner.run()
        all_accs.append(acc)
    save_results_to_csv(args, all_accs)
    
if __name__ == "__main__":
    main()
