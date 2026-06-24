import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from scipy.spatial.distance import euclidean
import matplotlib.ticker as mtick

# Set aesthetically pleasing chart style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)

# Define result directories
RESULTS_DIR = 'results/'
OUTPUT_DIR = 'analysis_results/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_csv(file_path):
    """Load CSV file, calculate 3D Euclidean distance, and perform basic data cleaning"""
    df = pd.read_csv(file_path)
    
    # Extract mode and test type from filename
    filename = os.path.basename(file_path)
    parts = filename.replace('.csv', '').split('_')
    mode = parts[-1]  # aruco, mediapipe or fusion
    test_type = '_'.join(parts[:-1])
    
    # Add this information as columns
    df['mode'] = mode
    df['test_type'] = test_type
    
    # Remove potential NaN rows
    df = df.dropna(subset=['frame_num']).reset_index(drop=True)
    
    return df

def calculate_detection_success(df, mode):
    """Calculate detection success rate for specific mode"""
    if mode == 'aruco':
        return df['aruco_detected'].mean() * 100
    elif mode == 'mediapipe':
        return df['mediapipe_detected'].mean() * 100
    elif mode == 'fusion':
        # For fusion, check if fused_pos columns have values
        has_fusion = ~(df['fused_pos_x'].isna())
        return has_fusion.mean() * 100
    return 0

def calculate_tracking_errors(df, mode):
    """Calculate tracking errors (if ground truth is available)"""
    # First check if ground truth is available
    if df['gt_pos_x'].isna().all():
        return None, None  # No ground truth available
    
    # Select coordinate columns based on mode
    if mode == 'aruco':
        x_col, y_col, z_col = 'aruco_tvec_x', 'aruco_tvec_y', 'aruco_tvec_z'
    elif mode == 'mediapipe':
        # Note: MediaPipe might only have 2D coordinates, may need adjustment
        return None, None
    elif mode == 'fusion':
        x_col, y_col, z_col = 'fused_pos_x', 'fused_pos_y', 'fused_pos_z'
    
    # Calculate Euclidean distance
    errors = []
    for _, row in df.dropna(subset=[x_col, 'gt_pos_x']).iterrows():
        actual = np.array([row[x_col], row[y_col], row[z_col]])
        ground_truth = np.array([row['gt_pos_x'], row['gt_pos_y'], row['gt_pos_z']])
        error = np.linalg.norm(actual - ground_truth)
        errors.append(error)
    
    if not errors:
        return None, None
    
    # Calculate Mean Absolute Error and Root Mean Square Error
    mae = np.mean(errors)
    rmse = np.sqrt(np.mean(np.square(errors)))
    
    return mae, rmse

def analyze_accuracy():
    """Analyze accuracy of static points and motion trajectories"""
    # Collect all accuracy test files
    accuracy_files = glob.glob(os.path.join(RESULTS_DIR, 'accuracy_*.csv'))
    
    # Group by test type
    static_files = [f for f in accuracy_files if 'static_point' in f]
    motion_files = [f for f in accuracy_files if 'motion_ruler' in f]
    
    # Analyze static point accuracy
    results_static = []
    for file in static_files:
        df = load_csv(file)
        mode = df['mode'].iloc[0]
        point_num = file.split('point')[1].split('_')[0]
        mae, rmse = calculate_tracking_errors(df, mode)
        
        if mae is not None:
            results_static.append({
                'Point': f'Point {point_num}',
                'Mode': mode.capitalize(),
                'MAE (m)': mae,
                'RMSE (m)': rmse
            })
    
    # Create static point accuracy table
    if results_static:
        df_static = pd.DataFrame(results_static)
        
        # Generate comparison bar chart
        plt.figure(figsize=(12, 8))
        
        # Draw MAE bar chart for each point
        sns.barplot(x='Point', y='MAE (m)', hue='Mode', data=df_static)
        plt.title('Mean Absolute Error by Point and Detection Mode')
        plt.ylabel('MAE (meters)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'static_points_mae.png'), dpi=300)
        
        # Draw RMSE bar chart for each point
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Point', y='RMSE (m)', hue='Mode', data=df_static)
        plt.title('Root Mean Square Error by Point and Detection Mode')
        plt.ylabel('RMSE (meters)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'static_points_rmse.png'), dpi=300)
        
        # Print table
        print("Static Point Accuracy Analysis Results:")
        print(df_static.to_string(index=False))
        df_static.to_csv(os.path.join(OUTPUT_DIR, 'static_points_accuracy.csv'), index=False)
    
    # Analyze motion trajectory accuracy
    results_motion = []
    for file in motion_files:
        df = load_csv(file)
        mode = df['mode'].iloc[0]
        mae, rmse = calculate_tracking_errors(df, mode)
        
        if mae is not None:
            results_motion.append({
                'Mode': mode.capitalize(),
                'MAE (m)': mae,
                'RMSE (m)': rmse
            })
    
    # Create motion trajectory accuracy table
    if results_motion:
        df_motion = pd.DataFrame(results_motion)
        
        # Generate comparison bar chart
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='MAE (m)', data=df_motion)
        plt.title('Motion Path Tracking - Mean Absolute Error')
        plt.ylabel('MAE (meters)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'motion_path_mae.png'), dpi=300)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='RMSE (m)', data=df_motion)
        plt.title('Motion Path Tracking - Root Mean Square Error')
        plt.ylabel('RMSE (meters)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'motion_path_rmse.png'), dpi=300)
        
        # Print table
        print("\nMotion Trajectory Accuracy Analysis Results:")
        print(df_motion.to_string(index=False))
        df_motion.to_csv(os.path.join(OUTPUT_DIR, 'motion_path_accuracy.csv'), index=False)


def analyze_success_rate():
    """Analyze detection success rates under different conditions"""
    # Collect all success rate test files
    success_files = glob.glob(os.path.join(RESULTS_DIR, 'success_*.csv'))
    
    # Group by test type
    distance_files = [f for f in success_files if 'distance' in f]
    angle_files = [f for f in success_files if 'angle' in f]
    
    # Analyze distance effect
    results_distance = []
    for file in distance_files:
        df = load_csv(file)
        mode = df['mode'].iloc[0]
        distance = file.split('distance_')[1].split('_')[0]
        
        # Calculate success rate
        success_rate = calculate_detection_success(df, mode)
        results_distance.append({
            'Distance': distance,
            'Mode': mode.capitalize(),
            'Success Rate (%)': success_rate
        })
    
    # Create distance success rate table and chart
    if results_distance:
        df_distance = pd.DataFrame(results_distance)
        
        # Draw success rate chart
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Distance', y='Success Rate (%)', hue='Mode', data=df_distance)
        plt.title('Detection Success Rate by Distance')
        plt.ylabel('Success Rate (%)')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'distance_success_rate.png'), dpi=300)
        
        # Print table
        print("\nDistance Effect Analysis Results:")
        print(df_distance.to_string(index=False))
        df_distance.to_csv(os.path.join(OUTPUT_DIR, 'distance_success_rate.csv'), index=False)
    
    # Analyze angle effect
    results_angle = []
    for file in angle_files:
        df = load_csv(file)
        mode = df['mode'].iloc[0]
        if 'frontal' in file:
            angle = 'Frontal'
        else:
            angle = file.split('angle_')[1].split('_')[0]
        
        # Calculate success rate
        success_rate = calculate_detection_success(df, mode)
        results_angle.append({
            'Angle': angle,
            'Mode': mode.capitalize(),
            'Success Rate (%)': success_rate
        })
    
    # Create angle success rate table and chart
    if results_angle:
        df_angle = pd.DataFrame(results_angle)
        
        # Draw success rate chart
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Angle', y='Success Rate (%)', hue='Mode', data=df_angle)
        plt.title('Detection Success Rate by Viewing Angle')
        plt.ylabel('Success Rate (%)')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'angle_success_rate.png'), dpi=300)
        
        # Print table
        print("\nAngle Effect Analysis Results:")
        print(df_angle.to_string(index=False))
        df_angle.to_csv(os.path.join(OUTPUT_DIR, 'angle_success_rate.csv'), index=False)

def analyze_robustness():
    """Analyze robustness test results (occlusion and fast motion)"""
    # Collect all robustness test files
    robustness_files = glob.glob(os.path.join(RESULTS_DIR, 'robustness_*.csv'))
    
    # Group by test type
    aruco_occlusion_files = [f for f in robustness_files if 'occlusion_aruco' in f]
    hand_occlusion_files = [f for f in robustness_files if 'occlusion_hand' in f]
    motion_files = [f for f in robustness_files if 'motion_fast' in f]
    
    # 1. ArUco marker occlusion analysis
    analyze_occlusion_recovery(aruco_occlusion_files, 'aruco', 'ArUco Marker Occlusion')
    
    # 2. Hand occlusion analysis
    analyze_occlusion_recovery(hand_occlusion_files, 'hand', 'Hand Occlusion')
    
    # 3. Fast motion analysis
    analyze_fast_motion(motion_files)

def analyze_occlusion_recovery(files, occlusion_type, title_prefix):
    """Analyze occlusion recovery capability"""
    all_results = []
    
    for file in files:
        df = load_csv(file)
        mode = df['mode'].iloc[0]
        
        # 1. Calculate overall detection success rate
        success_rate = calculate_detection_success(df, mode)
        
        # 2. Identify occlusion events (find where detection state changes from True to False, then back to True)
        is_detected = False
        if mode == 'aruco':
            is_detected = df['aruco_detected']
        elif mode == 'mediapipe':
            is_detected = df['mediapipe_detected']
        elif mode == 'fusion':
            is_detected = ~df['fused_pos_x'].isna()
        
        # Calculate loss and recovery events
        recovery_times = []
        detection_loss_start = None
        
        for i in range(1, len(is_detected)):
            # Detection loss
            if is_detected.iloc[i-1] and not is_detected.iloc[i]:
                detection_loss_start = df['frame_num'].iloc[i]
            
            # Detection recovery
            if detection_loss_start is not None and not is_detected.iloc[i-1] and is_detected.iloc[i]:
                recovery_time = df['frame_num'].iloc[i] - detection_loss_start
                recovery_times.append(recovery_time)
                detection_loss_start = None
        
        # Calculate average recovery time (in frames)
        avg_recovery_frames = np.mean(recovery_times) if recovery_times else float('nan')
        
        all_results.append({
            'Mode': mode.capitalize(),
            'Success Rate (%)': success_rate,
            'Avg Recovery Time (frames)': avg_recovery_frames,
            'Recovery Events': len(recovery_times)
        })
    
    # Create occlusion recovery capability table
    if all_results:
        df_recovery = pd.DataFrame(all_results)
        
        # Draw recovery time comparison chart
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='Avg Recovery Time (frames)', data=df_recovery)
        plt.title(f'{title_prefix} - Average Recovery Time')
        plt.ylabel('Recovery Time (frames)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'{occlusion_type}_occlusion_recovery.png'), dpi=300)
        
        # Draw success rate comparison chart
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='Success Rate (%)', data=df_recovery)
        plt.title(f'{title_prefix} - Overall Success Rate')
        plt.ylabel('Success Rate (%)')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'{occlusion_type}_occlusion_success.png'), dpi=300)
        
        # Print table
        print(f"\n{title_prefix} Analysis Results:")
        print(df_recovery.to_string(index=False))
        df_recovery.to_csv(os.path.join(OUTPUT_DIR, f'{occlusion_type}_occlusion_analysis.csv'), index=False)

def analyze_fast_motion(files):
    """Analyze performance during fast motion"""
    all_results = []
    position_stability = []
    
    for file in files:
        df = load_csv(file)
        mode = df['mode'].iloc[0]
        
        # 1. Calculate overall detection success rate
        success_rate = calculate_detection_success(df, mode)
        
        # 2. Calculate variance of frame-to-frame position changes (stability)
        if mode == 'aruco':
            x_col, y_col, z_col = 'aruco_tvec_x', 'aruco_tvec_y', 'aruco_tvec_z'
            normalization_factor = 1.0  # Already in meter units
        elif mode == 'mediapipe':
            # For MediaPipe, we only have 2D positions
            x_col, y_col = 'mediapipe_wrist_2d_x', 'mediapipe_wrist_2d_y'
            z_col = None
            
            # Calculate MediaPipe coordinate range for normalization
            # Note: If normalized coordinates (0-1), can use a fixed coefficient
            # If pixel coordinates, need to calculate range and normalize
            x_range = df[x_col].max() - df[x_col].min() if not df[x_col].isna().all() else 1
            y_range = df[y_col].max() - df[y_col].min() if not df[y_col].isna().all() else 1
            
            # Standardize MediaPipe data to approximate meter units by multiplying by a scale factor
            # Assume typical hand motion range is 0.3 meters
            typical_hand_motion_range = 0.3  # meters
            normalization_factor = typical_hand_motion_range / max(x_range, y_range) if max(x_range, y_range) > 0 else 1
        elif mode == 'fusion':
            x_col, y_col, z_col = 'fused_pos_x', 'fused_pos_y', 'fused_pos_z'
            normalization_factor = 1.0  # Already in meter units
        
        # Calculate frame-to-frame position changes
        position_changes = []
        prev_pos = None
        
        for i, row in df.iterrows():
            if pd.isna(row[x_col]):
                continue
                
            if z_col:
                current_pos = np.array([row[x_col], row[y_col], row[z_col]])
            else:
                # Apply normalization to MediaPipe coordinates
                current_pos = np.array([row[x_col] * normalization_factor, 
                                       row[y_col] * normalization_factor])
                
            if prev_pos is not None:
                change = np.linalg.norm(current_pos - prev_pos)
                position_changes.append(change)
            
            prev_pos = current_pos
        
        jitter = np.std(position_changes) if position_changes else float('nan')
        
        all_results.append({
            'Mode': mode.capitalize(),
            'Success Rate (%)': success_rate,
            'Position Jitter': jitter,
            'Normalization Factor': normalization_factor
        })
        
        # Collect frame-to-frame change data for plotting
        if position_changes:
            for pc in position_changes:
                position_stability.append({
                    'Mode': mode.capitalize(),
                    'Frame-to-Frame Change': pc,
                    'Raw Frame-to-Frame Change': pc / normalization_factor if mode.lower() == 'mediapipe' else pc
                })
    
    # Create fast motion analysis table
    if all_results:
        df_motion = pd.DataFrame(all_results)
        
        # Draw success rate comparison chart
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='Success Rate (%)', data=df_motion)
        plt.title('Fast Motion - Detection Success Rate')
        plt.ylabel('Success Rate (%)')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'fast_motion_success.png'), dpi=300)
        
        # Draw jitter comparison chart (normalized)
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='Position Jitter', data=df_motion)
        plt.title('Fast Motion - Normalized Position Jitter (Lower is Better)')
        plt.ylabel('Position Jitter (std of frame-to-frame changes in m)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'fast_motion_jitter.png'), dpi=300)
        
        # Draw frame-to-frame change distribution chart (normalized)
        if position_stability:
            df_stability = pd.DataFrame(position_stability)
            plt.figure(figsize=(12, 8))
            sns.boxplot(x='Mode', y='Frame-to-Frame Change', data=df_stability)
            plt.title('Fast Motion - Distribution of Normalized Frame-to-Frame Position Changes')
            plt.ylabel('Position Change (m)')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'fast_motion_changes_boxplot.png'), dpi=300)
            
            # Can also draw raw data distribution chart (for reference)
            plt.figure(figsize=(12, 8))
            sns.boxplot(x='Mode', y='Raw Frame-to-Frame Change', data=df_stability)
            plt.title('Fast Motion - Distribution of Raw Frame-to-Frame Position Changes')
            plt.ylabel('Raw Position Change (respective units)')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'fast_motion_raw_changes_boxplot.png'), dpi=300)
        
        # Print table
        print("\nFast Motion Analysis Results (MediaPipe data normalized):")
        print(df_motion.to_string(index=False))
        df_motion.to_csv(os.path.join(OUTPUT_DIR, 'fast_motion_analysis.csv'), index=False)

def analyze_processing_time():
    """Analyze processing time (based on the most recent 10 log files)"""
    # Use all CSVs to get average processing time
    all_files = glob.glob(os.path.join(RESULTS_DIR, '*.csv'))
    
    # Group by mode
    aruco_files = [f for f in all_files if f.endswith('_aruco.csv')]
    mediapipe_files = [f for f in all_files if f.endswith('_mediapipe.csv')]
    fusion_files = [f for f in all_files if f.endswith('_fusion.csv')]
    
    # Extract processing times from the most recent 10 log files
    log_files = glob.glob('logs/perf_*.txt')
    operation_times = {
        'ArUco Detection': [],
        'MediaPipe Detection': [],
        'Data Fusion': [],
        'Total Frame Processing': []
    }
    
    if log_files:
        # Sort by creation time, select the 10 most recent log files
        sorted_logs = sorted(log_files, key=os.path.getctime, reverse=True)
        recent_logs = sorted_logs[:min(10, len(sorted_logs))]
        
        print(f"Analyzing the {len(recent_logs)} most recent log files...")
        
        # Process each log file
        for log_file in recent_logs:
            try:
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                
                for line in lines:
                    parts = line.strip().split(': ')
                    if len(parts) == 2:
                        operation = parts[0]
                        if 'average=' in parts[1]:
                            avg_time = float(parts[1].split('average=')[1].split('s')[0])
                            
                            if 'aruco_full' in operation:
                                operation_times['ArUco Detection'].append(avg_time)
                            elif 'skeleton_full' in operation:
                                operation_times['MediaPipe Detection'].append(avg_time)
                            elif 'fusion_full' in operation:
                                operation_times['Data Fusion'].append(avg_time)
                            elif 'frame_processing' in operation:
                                operation_times['Total Frame Processing'].append(avg_time)
            except Exception as e:
                print(f"Error processing log file {log_file}: {e}")
    
    # Calculate average time for each operation
    timing_data = []
    for operation, times in operation_times.items():
        if times:
            avg_time = np.mean(times)
            timing_data.append({
                'Operation': operation,
                'Average Time (s)': avg_time,
                'Samples': len(times),
                'Min Time (s)': np.min(times),
                'Max Time (s)': np.max(times),
                'Std Dev (s)': np.std(times)
            })
    
    # Create time performance table
    if timing_data:
        df_timing = pd.DataFrame(timing_data)
        
        # Draw processing time comparison chart
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Operation', y='Average Time (s)', data=df_timing)
        plt.title('Average Processing Time by Operation (Across Multiple Logs)')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45)
        
        # Add error lines to show standard deviation
        for i, row in df_timing.iterrows():
            plt.errorbar(i, row['Average Time (s)'], 
                        yerr=row['Std Dev (s)'], 
                        fmt='o', color='black', 
                        capsize=5, capthick=1, elinewidth=1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'processing_time.png'), dpi=300)
        
        # Calculate average FPS and its variance
        total_frame_times = df_timing[df_timing['Operation'] == 'Total Frame Processing']
        if len(total_frame_times) > 0:
            avg_time = total_frame_times['Average Time (s)'].values[0]
            fps = 1.0 / avg_time
            min_time = total_frame_times['Min Time (s)'].values[0]
            max_fps = 1.0 / min_time if min_time > 0 else float('inf')
            max_time = total_frame_times['Max Time (s)'].values[0]
            min_fps = 1.0 / max_time if max_time > 0 else float('inf')
            
            print(f"\nEstimated frame rate: {fps:.2f} FPS (range: {min_fps:.2f} - {max_fps:.2f} FPS)")
        
        # Print table
        print("\nProcessing Time Analysis Results (based on multiple log files):")
        print(df_timing.to_string(index=False))
        df_timing.to_csv(os.path.join(OUTPUT_DIR, 'processing_time_analysis.csv'), index=False)
        
        # Create detailed performance distribution chart
        plt.figure(figsize=(15, 10))
        data_for_boxplot = []
        
        for operation, times in operation_times.items():
            if times:
                for t in times:
                    data_for_boxplot.append({
                        'Operation': operation,
                        'Processing Time (s)': t
                    })
        
        if data_for_boxplot:
            df_distribution = pd.DataFrame(data_for_boxplot)
            sns.boxplot(x='Operation', y='Processing Time (s)', data=df_distribution)
            plt.title('Distribution of Processing Times Across Multiple Logs')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'processing_time_distribution.png'), dpi=300)


def run_comprehensive_analysis():
    """Run all analysis functions and generate a comprehensive report"""
    print("Starting comprehensive data analysis...")
    
    # Run each analysis function
    analyze_accuracy()
    analyze_success_rate()
    analyze_robustness()
    analyze_processing_time()
    
    # Create comprehensive comparison charts
    create_comparative_summary()
    
    print(f"\nAnalysis complete. Results saved to {OUTPUT_DIR} directory")

def create_comparative_summary():
    """Create comprehensive mode comparison summary charts"""
    # Collect data from all CSV files
    all_files = glob.glob(os.path.join(RESULTS_DIR, '*.csv'))
    
    # Calculate overall average metrics for each mode
    mode_metrics = {
        'Aruco': {'success_rate': [], 'files_analyzed': 0},
        'Mediapipe': {'success_rate': [], 'files_analyzed': 0},
        'Fusion': {'success_rate': [], 'files_analyzed': 0}
    }
    
    for file in all_files:
        df = load_csv(file)
        mode = df['mode'].iloc[0].capitalize()
        
        if mode in mode_metrics:
            success_rate = calculate_detection_success(df, mode.lower())
            mode_metrics[mode]['success_rate'].append(success_rate)
            mode_metrics[mode]['files_analyzed'] += 1
    
    # Calculate averages
    summary_data = []
    for mode, metrics in mode_metrics.items():
        if metrics['success_rate']:
            avg_success = np.mean(metrics['success_rate'])
            summary_data.append({
                'Mode': mode,
                'Average Success Rate (%)': avg_success,
                'Files Analyzed': metrics['files_analyzed']
            })
    
    # Create summary table
    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        
        # Draw average success rate comparison chart
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Mode', y='Average Success Rate (%)', data=df_summary)
        plt.title('Overall Average Detection Success Rate Comparison')
        plt.ylabel('Success Rate (%)')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'overall_success_comparison.png'), dpi=300)
        
        # Print table
        print("\nMode Comparison Summary:")
        print(df_summary.to_string(index=False))
        df_summary.to_csv(os.path.join(OUTPUT_DIR, 'mode_comparison_summary.csv'), index=False)

# Execute main analysis workflow
if __name__ == "__main__":
    run_comprehensive_analysis()