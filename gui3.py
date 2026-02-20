import sys
import subprocess
import numpy as np
import pandas as pd
import joblib
from PyQt5.QtCore import QTimer, Qt

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QLineEdit, QPushButton,
    QVBoxLayout, QComboBox, QWidget, QStatusBar,QMessageBox, QScrollArea,QTextEdit, QHBoxLayout, QGridLayout
)
from PyQt5.QtCore import QFile, QTextStream
from PyQt5.QtGui import QFont
from PyQt5.QtCore import Qt
import threading


# Load pre-trained models and the scaler
model_files = {
    'Logistic Regression': 'logistic_regression_churn_model.pkl',
    'Decision Tree': 'decision_tree_churn_model.pkl',
    'Random Forest': 'random_forest_churn_model.pkl',
    'XGBoost': 'xgboost_churn_model.pkl',
    'Neural Network': 'neural_network_churn_model.pkl',
    'SVM': 'svm_churn_model.pkl'
}

# Load scaler (required for models that need scaled inputs)
scaler = joblib.load('scaler.pkl')

# Load dataset to retrieve feature ranges and rows
df = pd.read_csv('churn_prediction_dataset.csv')
features = df.drop(columns=['label']).columns.tolist()

# Calculate min and max for each feature in the dataset
feature_ranges = df.drop(columns=['label']).agg([min, max]).T.to_dict()

# Function to transform user input to scaled data
def transform_input(user_data):
    user_df = pd.DataFrame([user_data], columns=features)
    user_df_scaled = scaler.transform(user_df)
    return user_df_scaled

# Function to transform user input to scaled data
def transform_input(user_data):
    user_df = pd.DataFrame([user_data], columns=features)
    user_df_scaled = scaler.transform(user_df)
    return user_df_scaled

# Function to project feature changes over a variable time frame
def project_features(user_input, months=0):
    # Assuming a simple model of linear change; adjust as needed based on your analysis
    projection_rate = {
        'feature1': -0.05,  # Example: a 5% decrease per year
        'feature2': 0.03,   # Example: a 3% increase per year
        # Add other features and their expected changes
    }

    # Calculate years from months
    years = months / 12
    projected_input = user_input.copy()
    
    for feature, change_rate in projection_rate.items():
        if feature in features:
            projected_input[features.index(feature)] += projected_input[features.index(feature)] * change_rate * years

    return projected_input


class ChurnPredictionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('DEVELOPMENT OF A CHURN PREDICTION MODEL FOR MTC')
        self.setGeometry(90, 90, 600, 600)  # Adjusted window size for more space
        self.setMinimumSize(800, 600)  # Prevent resizing smaller than this
        self.process = None  # To store the process

        # QTimer to update UI safely
        self.timer = QTimer()  # Initialize the QTimer in the constructor
        self.timer.timeout.connect(self.update_output)

        # Create a central widget
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        
         # Status bar to display results
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        # Create a layout and add a widget
        self.layout = QVBoxLayout()  # Create layout
        central_widget.setLayout(self.layout)  # Set the layout to the central widget

        # Load and apply styles from the CSS file
        self.load_styles()

        # Main layout widget
        self.main_widget = QWidget()
        self.main_layout = QHBoxLayout(self.main_widget)  # Main layout is horizontal

        # Left side: Feature input section with scroll area
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.left_widget = QWidget()
        self.left_layout = QVBoxLayout(self.left_widget)

        # Right side: Model and buttons
        self.right_layout = QVBoxLayout()

        # Dropdown for model selection
        self.model_selector = QComboBox(self)
        self.model_selector.addItems(model_files.keys())
        self.right_layout.addWidget(QLabel('Choose Model'))
        self.right_layout.addWidget(self.model_selector)

        # Dropdown for selecting an index from the dataset
        self.index_selector = QComboBox(self)
        self.index_selector.addItems([str(i) for i in df.index])
        self.index_selector.currentIndexChanged.connect(self.populate_fields_from_index)
        self.right_layout.addWidget(QLabel('Select Data Index'))
        self.right_layout.addWidget(self.index_selector)
        
        # Input field for variable time frame
        self.time_frame_input = QLineEdit(self)
        self.time_frame_input.setPlaceholderText('Enter time frame in months (e.g., 24 for 2 years)')
        self.left_layout.addWidget(QLabel('Time Frame (Months)'))
        self.left_layout.addWidget(self.time_frame_input)
        self.time_frame_input.setStyleSheet(self.time_style())
        self.time_frame_input.setFixedSize(300, 30)  # Fixed width: 250px, Height: 30px



        # Input fields for each feature with fixed size and placeholder text
        self.feature_inputs = {}
        for feature in features:
            label = QLabel(feature.capitalize())
            line_edit = QLineEdit(self)

            # Set fixed size for input fields
            line_edit.setFixedSize(300, 30)  # Fixed width: 250px, Height: 30px
            
            min_value = feature_ranges['min'][feature]
            max_value = feature_ranges['max'][feature]
            placeholder_text = f'Enter {feature} (Range: {min_value:.2f} to {max_value:.2f})'
            line_edit.setPlaceholderText(placeholder_text)
            
            self.left_layout.addWidget(label)
            self.left_layout.addWidget(line_edit)
            self.feature_inputs[feature] = line_edit
            
        # Button to trigger prediction
        self.predict_button = QPushButton('Predict', self)
        self.predict_button.clicked.connect(self.make_prediction)
        self.right_layout.addWidget(self.predict_button)
        self.predict_button.setFixedSize(200, 40)

                     
        # Button to trigger Train
        self.predict_button = QPushButton('🚂 Train', self)
        self.predict_button.clicked.connect(self.run_train)
        self.right_layout.addWidget(self.predict_button)
        self.predict_button.setFixedSize(200, 40)

        
        # Button to trigger Graphs
        self.predict_button = QPushButton(' 📈 Graphs and analysis', self)
        self.predict_button.clicked.connect(self.run_plot)
        self.right_layout.addWidget(self.predict_button)
        self.predict_button.setFixedSize(200, 40)

        # Button to trigger reset
        self.predict_button = QPushButton('🔄reset plots', self)
        self.predict_button.clicked.connect(self.reset_plot)
        self.right_layout.addWidget(self.predict_button)
        self.predict_button.setFixedSize(200, 40)

        
        # Output Area with TV-like Appearance
        self.output_area = QTextEdit(self)
        self.output_area.setReadOnly(True)
        self.output_area.setStyleSheet(self.tv_display_style())
        self.right_layout.addWidget(self.output_area)

        self.setLayout(self.right_layout)
        self.resize(400, 400)
        
        self.output_area.append("MASTERS OF SCIENCE IN INFORMATION & TECHNOLOGY  : UNIVERSITY OF NAMIBIA")
        self.output_area.append("                           ")
        self.output_area.append("xxxxx yyyyy  222117591  ")
        self.output_area.append("                           ")
        self.output_area.append("                           ")

        # Add stretch to make the right-side layout expand dynamically
        self.right_layout.addStretch(1)

        # Set up scrollable area for feature inputs
        self.scroll_area.setWidget(self.left_widget)

        # Add the scroll area and the right layout to the main horizontal layout
        self.main_layout.addWidget(self.scroll_area)  # Feature input on the left
        self.main_layout.addLayout(self.right_layout)  # Model and buttons on the right

        self.setCentralWidget(self.main_widget)
    
    def time_style(self):
        return """
            QLineEdit {
                background-color: #cfc8af;  /* Black background */
                color: #0b0c0b;          /* Green text */
                border: 1px solid #444;  /* Outer border */
                border-radius: 10px;     /* Rounded corners */
                padding: 5px;           /* Inner padding */
                font-size: 12px;         /* Font size */

            }
            QLabel {
                font-size: 14px;  /* Font size for labels */
                margin: 2px;      /* Space around labels */
                font-weight: bold;
                color: #289028;

            }

        """
    def tv_display_style(self):
        return """
            QTextEdit {
                background-color: #000;  /* Black background */
                color: #00ff00;          /* Green text */
                border: 5px solid #444;  /* Outer border */
                border-radius: 15px;     /* Rounded corners */
                padding: 10px;           /* Inner padding */
                font-size: 16px;         /* Font size */
                font-family: 'Courier New'; /* Monospaced font for a TV look */

            }
            QTextEdit::verticalScrollBar {
                border: none;
                background: #444;
                width: 10px;
                margin: 0px;
            }
            QTextEdit::verticalScrollBar::handle {
                background: #666;
                min-height: 20px;
            }
            QTextEdit::verticalScrollBar::handle:hover {
                background: #777;
            }
        """
    def update_output(self):
        if self.process is None:
            return

        # Check if the process has finished
        if self.process.poll() is not None:
            # Process has finished
            self.timer.stop()  # Stop the timer
            self.process = None
            self.output_area.append("Plot finished.")
            return

        # Read available output
        output = self.process.stdout.readline()
        if output:
            self.output_area.append(output.decode('utf-8').strip())

                
    def run_plot(self):
        if self.process is None:
            self.process = subprocess.Popen(['python', 'plot.py'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            threading.Thread(target=self.update_output).start()
            self.output_area.append("Plot started.")
        else:
            self.output_area.append("Plot is already running.")

    def reset_plot(self):
        if self.process is not None:
            self.process.terminate()
            self.process = None
            self.output_area.append("Plot terminated.")
        else:
            self.output_area.append("No plot is running.")   
    def run_train(self):
        # Start the plot.py script

        if self.process is None:
            self.output_area.append("train started....")

            self.process = subprocess.Popen(['python', 'train.py'] , stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.timer.start(1)  # Start the QTimer to check for output every 100 ms
            print("train started...")
        else:
            print("train is already running.")
            

    def load_styles(self):
        """Load and apply CSS styles from a file."""
        file = QFile("styles.css")
        file.open(QFile.ReadOnly)
        stream = QTextStream(file)
        self.setStyleSheet(stream.readAll())
        file.close()


    def populate_fields_from_index(self):
        selected_index = int(self.index_selector.currentText())
        selected_row = df.loc[selected_index, features]

        for feature, value in selected_row.items():
            self.feature_inputs[feature].setText(str(value))

    def make_prediction(self):
        user_input = []
        try:
            for feature in features:
                value = float(self.feature_inputs[feature].text())
                min_value = feature_ranges['min'][feature]
                max_value = feature_ranges['max'][feature]
                if not (min_value <= value <= max_value):
                    raise ValueError(f"Value out of range for {feature}: {value}")
                user_input.append(value)
            
            # Get the time frame in months
            months = int(self.time_frame_input.text())
        except ValueError as e:
            self.show_error(f"Invalid input: {e}")
            return
        
        transformed_input = transform_input(user_input)

        selected_model_name = self.model_selector.currentText()
        selected_model_file = model_files[selected_model_name]
        
        try:
            model = joblib.load(selected_model_file)
        except FileNotFoundError:
            self.show_error(f"Model file {selected_model_file} not found.")
            return

        # Make current prediction
        current_prediction = model.predict(transformed_input)

        # Project features for future prediction
        projected_input = project_features(user_input, months=months)
        transformed_projected_input = transform_input(projected_input)

        # Make projected prediction
        future_prediction = model.predict(transformed_projected_input)

        # Show results
        current_result = "Churn" if current_prediction[0] == 1 else "No Churn"
        future_result = "Churn" if future_prediction[0] == 1 else "No Churn"
        self.status_bar.showMessage(f'Current Prediction: {current_result}, Projected Prediction in {months} months: {future_result}')
        self.output_area.append(f'Current Prediction: {current_result}, Projected Prediction in {months} months: {future_result}')
        self.show_message(f'Current Prediction: {current_result}, Projected Prediction in {months} months: {future_result}')


    def show_message(self, message):
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Information)
        msg.setText(message)
        msg.setWindowTitle("Result")
        msg.exec_()

    def show_error(self, message):
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Warning)
        msg.setText(message)
        msg.setWindowTitle("Error")
        msg.exec_()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = ChurnPredictionApp()
    window.show()
    sys.exit(app.exec_())
