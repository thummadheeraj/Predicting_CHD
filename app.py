import customtkinter as ctk
from tkinter import filedialog
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import pygame.mixer as mixer
import time
import os

# Initialize pygame mixer at the very beginning
try:
    mixer.init()
except Exception:
    print("Warning: Audio system could not be initialized")

# Set CustomTkinter appearance mode and color theme
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

# Light Mode Clinical Color scheme
BG_COLOR = "#F8FAFC"  # Light gray background
CARD_COLOR = "#FFFFFF"  # White cards
SIDEBAR_COLOR = "#F1F5F9"  # Light slate sidebar
ACCENT_COLOR = "#3B82F6"  # Blue accent for buttons
PREDICTION_BUTTON_COLOR = "#E11D48"  # Red for prediction button
SECONDARY_BUTTON_BORDER = "#E11D48"  # Red border for secondary buttons
TEXT_PRIMARY = "#1E293B"  # Dark text
TEXT_SECONDARY = "#64748B"  # Medium gray text
BORDER_COLOR = "#E2E8F0"  # Light border (shadow effect)

global df, X_train, X_test, y_train, y_test
global lgb_model
global status_label
global dataset_info_label, accuracy_labels
global diagnostic_results_card, pulse_heart_label
global warning_message_label, warning_explanation_label

def upload():
    global filename, df
    filename = filedialog.askopenfilename(initialdir="dataset")
    if filename:
        pathlabel.configure(text=filename.split('/')[-1] if '/' in filename else filename)
        df = pd.read_csv(filename)
        
        # Replace '?' with NaN
        df.replace('?', np.nan, inplace=True)

        # Fill missing values with mode for each column
        df.fillna(df.mode().iloc[0], inplace=True)
        
        results_text.delete('1.0', 'end')
        results_text.insert('end', 'Dataset loaded\n')
        results_text.insert('end', "Dataset Size: " + str(len(df)) + "\n")
        update_dataset_info()

def splitdataset(): 
    global df, X_train, X_test, y_train, y_test, label_encoders
    try:
        if 'df' not in globals() or df is None:
            results_text.insert('end', "Error: Please upload a dataset first!\n")
            return

        # Fit one LabelEncoder per categorical column and keep them for prediction
        label_encoders = {}
        for column in df.columns:
            if df[column].dtype == 'object':
                le = LabelEncoder()
                df[column] = le.fit_transform(df[column])
                label_encoders[column] = le

        X = df[["sbp","tobacco","ldl","adiposity","famhist","typea","obesity","alcohol","age"]]
        y = np.array(df["chd"])
       
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        # Display dataset split information
        results_text.delete('1.0', 'end')
        results_text.insert('end', "Dataset split\n")
        results_text.insert('end', "Splitted Training Size for Machine Learning : " + str(len(X_train)) + "\n")
        results_text.insert('end', "Splitted Test Size for Machine Learning    : " + str(len(X_test)) + "\n")
        
        # Display shapes of X_train, X_test, y_train, y_test
        results_text.insert('end', "\nShape of X_train: " + str(X_train.shape) + "\n")
        results_text.insert('end', "Shape of X_test: " + str(X_test.shape) + "\n")
        results_text.insert('end', "Shape of y_train: " + str(y_train.shape) + "\n")
        results_text.insert('end', "Shape of y_test: " + str(y_test.shape) + "\n\n")
        update_dataset_info()
    except Exception as e:
        results_text.insert('end', f"Error splitting dataset: {str(e)}\n")

def adaboost():
    global ada_acc
    try:
        if 'X_train' not in globals() or X_train is None:
            results_text.insert('end', "Error: Please split the dataset first!\n")
            return
        ada = AdaBoostClassifier(n_estimators=100, random_state=0)
        ada.fit(X_train, y_train)
        y_pred = ada.predict(X_test)
        ada_acc = accuracy_score(y_test, y_pred)
        result_text = f'Accuracy for AdaBoost is {ada_acc * 100:.2f}%\n'
        results_text.insert('end', result_text)
        update_accuracy_display()
    except Exception as e:
        results_text.insert('end', f"Error: {str(e)}\n")

def decision_tree():
    global dt_acc
    try:
        if 'X_train' not in globals() or X_train is None:
            results_text.insert('end', "Error: Please split the dataset first!\n")
            return
        dt = DecisionTreeClassifier(random_state=0)
        dt.fit(X_train, y_train)
        y_pred = dt.predict(X_test)
        dt_acc = accuracy_score(y_test, y_pred)
        result_text = f'Accuracy for Decision Tree is {dt_acc * 100:.2f}%\n'
        results_text.insert('end', result_text)
        update_accuracy_display()
    except Exception as e:
        results_text.insert('end', f"Error: {str(e)}\n")

def gradient_boosting():
    global gb_acc
    try:
        if 'X_train' not in globals() or X_train is None:
            results_text.insert('end', "Error: Please split the dataset first!\n")
            return
        gb = GradientBoostingClassifier(n_estimators=100, learning_rate=1.0, max_depth=1, random_state=0)
        gb.fit(X_train, y_train)
        y_pred = gb.predict(X_test)
        gb_acc = accuracy_score(y_test, y_pred)
        result_text = f'Accuracy for Gradient Boosting Machine is {gb_acc * 100:.2f}%\n'
        results_text.insert('end', result_text)
        update_accuracy_display()
    except Exception as e:
        results_text.insert('end', f"Error: {str(e)}\n")

def bagging():
    global bg_acc
    try:
        if 'X_train' not in globals() or X_train is None:
            results_text.insert('end', "Error: Please split the dataset first!\n")
            return
        bg = BaggingClassifier(n_estimators=100, random_state=0)
        bg.fit(X_train, y_train)
        y_pred = bg.predict(X_test)
        bg_acc = accuracy_score(y_test, y_pred)
        result_text = f'Accuracy for Bagging Classifier is {bg_acc * 100:.2f}%\n'
        results_text.insert('end', result_text)
        update_accuracy_display()
    except Exception as e:
        results_text.insert('end', f"Error: {str(e)}\n")

def xgboost():
    global xgb_acc
    try:
        if 'X_train' not in globals() or X_train is None:
            results_text.insert('end', "Error: Please split the dataset first!\n")
            return
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)
        params = {'max_depth': 3, 'eta': 1, 'objective': 'binary:logistic', 'seed': 42}
        xgb_model = xgb.train(params, dtrain)
        y_pred = (xgb_model.predict(dtest) > 0.5).astype(int)
        xgb_acc = accuracy_score(y_test, y_pred)
        result_text = f'Accuracy for XGBoost is {xgb_acc * 100:.2f}%\n'
        results_text.insert('end', result_text)
        update_accuracy_display()
    except Exception as e:
        results_text.insert('end', f"Error: {str(e)}\n")

def lightgbm():
    global lgb_acc, lgb_train, lgb_model
    try:
        if 'X_train' not in globals() or X_train is None:
            results_text.insert('end', "Error: Please split the dataset first!\n")
            return
        lgb_train = lgb.Dataset(X_train, y_train)
        lgb_test = lgb.Dataset(X_test, y_test, reference=lgb_train)
        params = {'boosting_type': 'gbdt', 'objective': 'binary', 'seed': 42, 'verbose': -1}
        lgb_model = lgb.train(params, lgb_train, num_boost_round=100, valid_sets=lgb_test)
        y_pred = (lgb_model.predict(X_test) > 0.5).astype(int)
        lgb_acc = accuracy_score(y_test, y_pred)
        result_text = f'Accuracy for LightGBM is {lgb_acc * 100:.2f}%\n'
        results_text.insert('end', result_text)
        update_accuracy_display()
    except Exception as e:
        results_text.insert('end', f"Error: {str(e)}\n")

def plot_bar_graph():
    try:
        # Check if all accuracy variables exist
        required_vars = ['ada_acc', 'dt_acc', 'gb_acc', 'bg_acc', 'xgb_acc', 'lgb_acc']
        globals_dict = globals()
        
        missing_vars = [var for var in required_vars if var not in globals_dict]
        if missing_vars:
            results_text.insert('end', f"Error: Please run all models first. Missing: {', '.join(missing_vars)}\n")
            return
        
        algorithms = ['AdaBoost', 'Decision Tree', 'Gradient Boosting', 'Bagging', 'XGBoost', 'LightGBM']
        accuracies = [ada_acc * 100, dt_acc * 100, gb_acc * 100, bg_acc * 100, xgb_acc * 100, lgb_acc * 100]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#17becf']
        
        plt.bar(algorithms, accuracies, color=colors)
        plt.xlabel('Algorithms')
        plt.ylabel('Accuracy (%)')
        plt.title('Accuracy of Machine Learning Algorithms')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        results_text.insert('end', f"Error plotting graph: {str(e)}\n")

def vibrate_window():
    """Vibrate the window using seismic alert logic"""
    x = main.winfo_x()
    y = main.winfo_y()
    
    for _ in range(10):
        main.geometry(f"+{x+8}+{y}")
        main.update()
        time.sleep(0.02)
        main.geometry(f"+{x-8}+{y}")
        main.update()
        time.sleep(0.02)
    
    main.geometry(f"+{x}+{y}")  # Reset to original position

def play_sound(sound_file):
    """Play a sound file using pygame mixer in a non-blocking way with 80% volume"""
    try:
        sound_path = os.path.join("assets", sound_file)
        if os.path.exists(sound_path):
            sound = mixer.Sound(sound_path)
            sound.set_volume(0.8)  # Set volume to 80%
            sound.play()  # Non-blocking playback
    except Exception as e:
        print(f"Error playing sound: {e}")

def update_status_scanning():
    """Update status area to show scanning animation"""
    status_label.configure(text="Analyzing...", text_color=TEXT_SECONDARY)
    
def update_status_result(is_detected):
    """Update status area with prediction result"""
    if is_detected:
        status_label.configure(text="Analysis Complete - High Risk Detected", text_color="#DC2626")
    else:
        status_label.configure(text="Analysis Complete - No Risk Detected", text_color="#16A34A")

def update_dataset_info():
    """Update dataset info card"""
    global dataset_info_label, df, X_train, X_test
    try:
        if 'df' in globals() and df is not None:
            dataset_size = len(df)
            num_features = len(df.columns)
            if 'X_train' in globals() and X_train is not None:
                train_size = len(X_train)
                test_size = len(X_test)
                info_text = f"Size: {dataset_size:,}\nFeatures: {num_features}\n\nTrain: {train_size:,}\nTest: {test_size:,}"
            else:
                info_text = f"Size: {dataset_size:,}\nFeatures: {num_features}"
            dataset_info_label.configure(text=info_text)
        else:
            dataset_info_label.configure(text="No dataset loaded")
    except Exception:
        dataset_info_label.configure(text="No dataset loaded")

def update_accuracy_display():
    """Update accuracy card with latest model accuracies"""
    global accuracy_labels
    try:
        algorithms = ['AdaBoost', 'Decision Tree', 'Gradient Boosting', 'Bagging', 'XGBoost', 'LightGBM']
        acc_vars = ['ada_acc', 'dt_acc', 'gb_acc', 'bg_acc', 'xgb_acc', 'lgb_acc']
        globals_dict = globals()
        
        for i, (algo, acc_var) in enumerate(zip(algorithms, acc_vars)):
            if acc_var in globals_dict and globals_dict[acc_var] is not None:
                acc_value = globals_dict[acc_var] * 100
                accuracy_labels[algo].configure(
                    text=f"{acc_value:.2f}%", 
                    text_color=PREDICTION_BUTTON_COLOR,
                    font=ctk.CTkFont(family="Inter", size=28, weight="bold")
                )
            else:
                accuracy_labels[algo].configure(text="--", text_color=TEXT_SECONDARY)
    except Exception as e:
        print(f"Error updating accuracy display: {e}")

def show_result_section(is_detected):
    """Display result directly in Diagnostic Results card"""
    global diagnostic_results_card, warning_message_label, warning_explanation_label
    
    # Hide warning labels if they exist
    try:
        warning_message_label.pack_forget()
        warning_explanation_label.pack_forget()
    except Exception:
        pass
    
    if is_detected:
        # CHD Detected - Update card styling
        diagnostic_results_card.configure(fg_color="#FEF2F2", border_color="#EF4444")
        message = "Coronary Heart Disease Detected"
        explanation = "The analysis indicates a high risk of coronary heart disease. Please consult with a healthcare professional immediately for further evaluation and appropriate medical care."
        text_color = "#DC2626"
    else:
        # Clean - Reset card styling
        diagnostic_results_card.configure(fg_color=CARD_COLOR, border_color=BORDER_COLOR)
        message = "No Coronary Heart Disease Detected"
        explanation = "The analysis shows no signs of coronary heart disease. Continue maintaining a healthy lifestyle with regular check-ups."
        text_color = "#16A34A"
    
    # Update or create warning message label
    warning_message_label.configure(text=message, text_color=text_color)
    warning_message_label.pack(pady=(20, 10))
    
    # Update or create warning explanation label
    warning_explanation_label.configure(text=explanation, text_color=TEXT_SECONDARY)
    warning_explanation_label.pack(pady=(0, 20))

def hide_result_section():
    """Hide the warning messages"""
    global warning_message_label, warning_explanation_label
    try:
        warning_message_label.pack_forget()
        warning_explanation_label.pack_forget()
    except Exception:
        pass

def predict():
    global lgb_model
    try:
        if 'lgb_model' not in globals() or lgb_model is None:
            results_text.insert('end', "Error: Please train the LightGBM model first!\n")
            return
        
        # Open file manager to select CSV file
        filename = filedialog.askopenfilename(title="Select CSV file", filetypes=[("CSV files", "*.csv")])

        if filename:
            # Show scanning status
            update_status_scanning()
            main.update()
            
            # Read the selected CSV file
            input_data = pd.read_csv(filename)

            # Fill missing values with mode for each column
            input_data.fillna(input_data.mode().iloc[0], inplace=True)

            # Apply the LabelEncoders fitted during training so encoding matches
            if 'label_encoders' not in globals():
                results_text.insert('end', "Error: Please train a model first.\n")
                return
            for column, le in label_encoders.items():
                if column in input_data.columns and input_data[column].dtype == 'object':
                    try:
                        input_data[column] = le.transform(input_data[column])
                    except ValueError as exc:
                        results_text.insert('end', f"Error: Unknown value in column '{column}': {exc}\n")
                        return

            # Extract required features
            if all(col in input_data.columns for col in ["sbp","tobacco","ldl","adiposity","famhist","typea","obesity","alcohol","age"]):
                input_features = input_data[["sbp","tobacco","ldl","adiposity","famhist","typea","obesity","alcohol","age"]]
            else:
                results_text.insert('end', "Error: Required features not found in the input file!\n")
                return

            # Small delay to show scanning animation
            time.sleep(0.5)
            
            # Perform prediction using LightGBM model
            y_pred = (lgb_model.predict(input_features) > 0.5).astype(int)

            # Display the prediction result
            is_detected = (y_pred[0] == 1)
            
            # Update status area with result
            update_status_result(is_detected)
            
            # Play sound and vibrate window if disease detected
            if is_detected:
                play_sound("alert.wav")
                vibrate_window()
            else:
                play_sound("success.wav")
            
            # Show result section instead of popup
            show_result_section(is_detected)
            
            result_msg = "Coronary Heart Disease Detected\n" if is_detected else "Coronary Heart Disease Not Detected\n"
            results_text.insert('end', result_msg)
    except Exception as e:
        results_text.insert('end', f"Error during prediction: {str(e)}\n")


# Create main window
main = ctk.CTk()
main.title("PREDICTING CORONARY HEART DISEASE USING AN IMPROVED LIGHTGBM MODEL")
main.geometry("1600x1000")
main.configure(fg_color=BG_COLOR)

# Modern sans-serif font (Inter or Segoe UI for headers, weight bold)
title_font = ctk.CTkFont(family="Inter", size=20, weight="bold")
header_font = ctk.CTkFont(family="Inter", size=16, weight="bold")
body_font = ctk.CTkFont(family="Inter", size=13)
accuracy_font = ctk.CTkFont(family="Inter", size=28, weight="bold")  # Large and bold for accuracy numbers

# Main container with sidebar and content area
main_container = ctk.CTkFrame(main, fg_color=BG_COLOR, corner_radius=0)
main_container.pack(fill="both", expand=True, padx=0, pady=0)

# Left-side Navigation Sidebar (deep slate)
sidebar = ctk.CTkFrame(main_container, fg_color=SIDEBAR_COLOR, width=280, corner_radius=0)
sidebar.pack(side="left", fill="y", padx=0, pady=0)
sidebar.pack_propagate(False)

# Sidebar title
sidebar_title = ctk.CTkLabel(
    sidebar,
    text="Model Selection",
    font=header_font,
    text_color=TEXT_PRIMARY
)
sidebar_title.pack(pady=(30, 25))

# Model selection buttons in sidebar (transparent with dark text)
model_button_style = {
    "width": 240,
    "height": 42,
    "corner_radius": 8,
    "font": ctk.CTkFont(family="Inter", size=13),
    "fg_color": "transparent",
    "hover_color": "#E2E8F0",
    "text_color": TEXT_PRIMARY,
    "border_width": 0
}

adaboostButton = ctk.CTkButton(sidebar, text="🔴 AdaBoost", command=adaboost, **model_button_style)
adaboostButton.pack(pady=6, padx=20)

dtButton = ctk.CTkButton(sidebar, text="🔴 Decision Tree", command=decision_tree, **model_button_style)
dtButton.pack(pady=6, padx=20)

gbButton = ctk.CTkButton(sidebar, text="🔴 Gradient Boosting", command=gradient_boosting, **model_button_style)
gbButton.pack(pady=6, padx=20)

baggingButton = ctk.CTkButton(sidebar, text="🔴 Bagging", command=bagging, **model_button_style)
baggingButton.pack(pady=6, padx=20)

xgbButton = ctk.CTkButton(sidebar, text="🔴 XGBoost", command=xgboost, **model_button_style)
xgbButton.pack(pady=6, padx=20)

lgbButton = ctk.CTkButton(sidebar, text="🔴 LightGBM", command=lightgbm, **model_button_style)
lgbButton.pack(pady=6, padx=20)

# Divider
divider = ctk.CTkFrame(sidebar, fg_color=BORDER_COLOR, height=1)
divider.pack(fill="x", padx=20, pady=20)

# Additional actions
plotButton = ctk.CTkButton(
    sidebar,
    text="📊 Plot Results",
    command=plot_bar_graph,
    width=240,
    height=42,
    corner_radius=8,
    font=ctk.CTkFont(family="Inter", size=13),
    fg_color="transparent",
    hover_color="#E2E8F0",
    text_color=TEXT_PRIMARY,
    border_width=0
)
plotButton.pack(pady=6, padx=20)

predict_button = ctk.CTkButton(
    sidebar,
    text="🔍 Run Prediction",
    command=predict,
    width=240,
    height=42,
    corner_radius=10,
    font=ctk.CTkFont(family="Inter", size=13, weight="bold"),
    fg_color=PREDICTION_BUTTON_COLOR,
    hover_color="#BE185D",
    text_color="#FFFFFF"
)
predict_button.pack(pady=6, padx=20)

# Main content area with Grid layout
content_area = ctk.CTkFrame(main_container, fg_color=BG_COLOR, corner_radius=0)
content_area.pack(side="right", fill="both", expand=True, padx=25, pady=25)

# Top row container for Patient Data Input and Model Selection cards
top_row = ctk.CTkFrame(content_area, fg_color=BG_COLOR)
top_row.pack(fill="x", pady=(0, 20))

# Patient Data Input Card (left)
patient_data_card = ctk.CTkFrame(
    top_row,
    fg_color=CARD_COLOR,
    corner_radius=15,
    border_width=1,
    border_color=BORDER_COLOR
)
patient_data_card.pack(side="left", fill="both", expand=True, padx=(0, 15))

patient_data_title = ctk.CTkLabel(
    patient_data_card,
    text="Patient Data Input",
    font=header_font,
    text_color=TEXT_PRIMARY
)
patient_data_title.pack(pady=(20, 15))

# Dataset operations buttons
dataset_button_frame = ctk.CTkFrame(patient_data_card, fg_color=CARD_COLOR)
dataset_button_frame.pack(fill="x", padx=20, pady=(0, 15))

uploadButton = ctk.CTkButton(
    dataset_button_frame,
    text="🩺 Upload Dataset",
    command=upload,
    width=140,
    height=38,
    corner_radius=10,
    font=ctk.CTkFont(family="Inter", size=12, weight="bold"),
    fg_color="transparent",
    hover_color="#FEE2E2",
    text_color=SECONDARY_BUTTON_BORDER,
    border_width=1,
    border_color=SECONDARY_BUTTON_BORDER
)
uploadButton.pack(side="left", padx=(0, 10))

splitButton = ctk.CTkButton(
    dataset_button_frame,
    text="📊 Split Dataset",
    command=splitdataset,
    width=140,
    height=38,
    corner_radius=10,
    font=ctk.CTkFont(family="Inter", size=12, weight="bold"),
    fg_color="transparent",
    hover_color="#FEE2E2",
    text_color=SECONDARY_BUTTON_BORDER,
    border_width=1,
    border_color=SECONDARY_BUTTON_BORDER
)
splitButton.pack(side="left")

pathlabel = ctk.CTkLabel(
    patient_data_card,
    text="No file selected",
    font=ctk.CTkFont(family="Inter", size=11),
    text_color=TEXT_SECONDARY,
    anchor="w"
)
pathlabel.pack(fill="x", padx=20, pady=(15, 10))

dataset_info_label = ctk.CTkLabel(
    patient_data_card,
    text="No dataset loaded",
    font=body_font,
    text_color=TEXT_SECONDARY,
    justify="left"
)
dataset_info_label.pack(fill="x", padx=20, pady=(0, 20))

# Model Selection Card (right)
model_selection_card = ctk.CTkFrame(
    top_row,
    fg_color=CARD_COLOR,
    corner_radius=15,
    border_width=1,
    border_color=BORDER_COLOR
)
model_selection_card.pack(side="right", fill="both", expand=True, padx=(20, 0))

model_selection_title = ctk.CTkLabel(
    model_selection_card,
    text="Model Accuracy",
    font=header_font,
    text_color=TEXT_PRIMARY
)
model_selection_title.pack(pady=(20, 15))

# Accuracy labels dictionary
accuracy_labels = {}
algorithms = ['AdaBoost', 'Decision Tree', 'Gradient Boosting', 'Bagging', 'XGBoost', 'LightGBM']
accuracy_scroll_frame = ctk.CTkScrollableFrame(model_selection_card, fg_color="#F8FAFC", corner_radius=10)
accuracy_scroll_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))

for algo in algorithms:
    algo_frame = ctk.CTkFrame(accuracy_scroll_frame, fg_color=CARD_COLOR, corner_radius=8, border_width=1, border_color=BORDER_COLOR)
    algo_frame.pack(fill="x", pady=4)
    
    algo_name = ctk.CTkLabel(
        algo_frame,
        text=algo,
        font=body_font,
        text_color=TEXT_PRIMARY,
        anchor="w"
    )
    algo_name.pack(side="left", padx=15, pady=10)
    
    acc_label = ctk.CTkLabel(
        algo_frame,
        text="--",
        font=accuracy_font,
        text_color=TEXT_SECONDARY
    )
    acc_label.pack(side="right", padx=15, pady=10)
    accuracy_labels[algo] = acc_label

# Diagnostic Results Card (large, bottom - spans full width)
diagnostic_results_card = ctk.CTkFrame(
    content_area,
    fg_color=CARD_COLOR,
    corner_radius=15,
    border_width=1,
    border_color=BORDER_COLOR
)
diagnostic_results_card.pack(fill="both", expand=True)

diagnostic_results_title = ctk.CTkLabel(
    diagnostic_results_card,
    text="Diagnostic Results",
    font=header_font,
    text_color=TEXT_PRIMARY
)
diagnostic_results_title.pack(pady=(20, 15))

# Pulsing heart animation in Diagnostic Results card (subtle animated heart)
pulse_heart_label = ctk.CTkLabel(
    diagnostic_results_card,
    text="❤️",
    font=ctk.CTkFont(family="Inter", size=60),
    text_color="#DC2626"  # Soft red for medical aesthetic
)
pulse_heart_label.pack(pady=(20, 10))

# Heart pulse animation variables
pulse_heart_size = 60
pulse_heart_expanding = True

def pulse_heart():
    """Continuously toggle heart font size between 60 and 70 every 1000ms for subtle animation"""
    global pulse_heart_size, pulse_heart_expanding
    
    if pulse_heart_expanding:
        pulse_heart_size = 70
        pulse_heart_expanding = False
    else:
        pulse_heart_size = 60
        pulse_heart_expanding = True
    
    # Update font size
    pulse_heart_label.configure(font=ctk.CTkFont(family="Inter", size=pulse_heart_size))
    
    # Schedule next pulse (1000ms for calmer animation)
    main.after(1000, pulse_heart)

# Start the heart pulse animation
main.after(1000, pulse_heart)

# Status text integrated directly in Diagnostic Results card
status_label = ctk.CTkLabel(
    diagnostic_results_card,
    text="Ready for Prediction",
    font=ctk.CTkFont(family="Inter", size=15),
    text_color=TEXT_SECONDARY
)
status_label.pack(pady=(0, 20))

# Warning message label (hidden by default, appears when prediction is made)
warning_message_label = ctk.CTkLabel(
    diagnostic_results_card,
    text="",
    font=ctk.CTkFont(family="Inter", size=18, weight="bold"),
    text_color=TEXT_PRIMARY,
    wraplength=800
)

# Warning explanation label (hidden by default, appears when prediction is made)
warning_explanation_label = ctk.CTkLabel(
    diagnostic_results_card,
    text="",
    font=ctk.CTkFont(family="Inter", size=14),
    text_color=TEXT_SECONDARY,
    wraplength=800,
    justify="left"
)

# Scrollable text area for results
results_text = ctk.CTkTextbox(
    diagnostic_results_card,
    corner_radius=10,
    font=ctk.CTkFont(family="Inter", size=13),
    fg_color="#F8FAFC",
    text_color=TEXT_PRIMARY,
    wrap="word",
    border_width=1,
    border_color=BORDER_COLOR
)
results_text.pack(fill="both", expand=True, padx=20, pady=(0, 20))

# Initialize results text
results_text.insert('1.0', 'Welcome to Coronary Heart Disease Prediction System\n\n')
results_text.insert('end', 'Please upload a dataset to begin.\n')

main.mainloop()
