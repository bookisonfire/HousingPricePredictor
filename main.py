# This is a python program that predicts housing
# prices based on house sizes using linear regression
# One of the most fundamental predictive modeling techniques.
# This program emphasizes data handling, model interpretation,
# and interactive program design.

# This program will:
# 1. Load dataset from CSV file
#     use a provided file (containing columns size(sqft) and price($))
#     use pandas to read and manage data
# 2. Explore and visualize the data
#     display basic stats (mean, min, manx, etc.)
#     plot the data w/ matplotlib to show relationships
# 3. Train a linear regression model
#     use scikit-learn to fit a model to the data
#     display the model's coefficient, intercept, and R? score
# 4. Visualize model fit
#     display scatter plot of the data
# 5. Predict price from user input
#     prompt the user to enter a house size
#     predict and display the price based on the model
#     handle invalid inputs gracefully
# 6. Modular design
#     organize the program using functions
#
# include sample data (housing_data.csv) with at least 20 rows
# try-except blocks for error handling
# comment your code and include a short README or doc block.

# import libraries
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Set up global variables
canvas = None
fig = None
axs = None
model = None
plot_frame = None

# define functions
def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
        return data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None

def get_mean(data):
    mean_price = data["price"].mean()
    mean_size = data["size"].mean()
    return mean_price, mean_size

def get_min(data):
    min_price = data["price"].min()
    min_size = data["size"].min()
    return min_price, min_size

def get_max(data):
    max_price = data["price"].max()
    max_size = data["size"].max()
    return max_price, max_size

def train_model(x, y):
    model = LinearRegression()
    # .fit() expects a 2D array so we must reshape the data from (N,) to (N, 1) because we only have 1 column
    model.fit(x.values.reshape(-1, 1), y)
    return model
    
# create plots for the data
def plot_data(data, sizes, layers, model=None, master=None):
    """
    Create two matplotlib plots inside a Tkinter window
        One plot for the data points with the regression line,
        And one plot for the stacked data with the regression line
    Args:
        data (dataframe): Contains 'size' and 'price' columns
        sizes (array-like): Size value used for the stackplot x-axis
        layers (list of array-like): List of arrays representing the stacked price layers
            (min, mean-min, max-mean)
        model (LinearRegression, optional): Trained model used to draw prediction line. Defaults to None.
        master (Tk widget, optional): Parent widget for the plots. Defaults to None.

    Returns:
        canvas (FigureCanvasTkAgg): Canvas widget containing the plots
        fig (Figure): The underlying matplotlib figure
        axs (array of Axes): The two plotted axes
    """
    # Create a figure with two subplots
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))

    # Scatter plot containing the data
    axs[0].scatter(data['size'], data['price'], label='Data')
    if model:
        # Create 100 evenly spaced values between the min and max size
        x_vals = np.linspace(data['size'].min(), data['size'].max(), 100)
        # Reshape into 2D array
        y_vals = model.predict(x_vals.reshape(-1, 1))
        # Plot the regression line
        axs[0].plot(x_vals, y_vals, label='Regression Line', color='red')
    # Set the plot title, labels, and legend
    axs[0].set_title('Housing Data')
    axs[0].set_xlabel('Size (sqft)')
    axs[0].set_ylabel('Price ($ USD(millions))')
    axs[0].legend()

    # Create a stackplot showing min, mean, and max price ranges
    axs[1].stackplot(sizes, layers, labels=["Min", "Mean", "Max"])
    # Add regression line if model is available
    if model:
        x_vals = np.linspace(data['size'].min(), data['size'].max(), 100)
        y_vals = model.predict(x_vals.reshape(-1, 1))
        axs[1].plot(x_vals, y_vals, label='Regression Line', color='red')
    axs[1].set_title('Housing Stats')
    axs[1].set_xlabel('Size (sqft)')
    axs[1].set_ylabel('Price ($ USD(millions))')
    axs[1].legend()

    # Adjust spacing between subplots so they don't overlap
    plt.tight_layout()

    # Embed plots into Tk window
    canvas = FigureCanvasTkAgg(fig, master=master)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
    
    # Add interactive toolbar for features like pan, zoom, etc
    global toolbar
    toolbar = NavigationToolbar2Tk(canvas, master)
    toolbar.update()
    

    return canvas, fig, axs

def plot_prediction_point(axs, canvas, sqft, predicted_price):
    # Takes user input (predicted_price) and plots it on the graphs
    axs[0].scatter([sqft], [predicted_price], color='red', s=100, label='Your Prediction')
    axs[1].scatter([sqft], [predicted_price], color='red', s=100, label='Your Prediction')
    canvas.draw()

def predict_price(entry_widget, output_label):
    """
    Takes user input (sqft) from a Tkinter Entry widget 
        and predicts the price based off the trained LR model
        updates a label widget with the predicted price
        and plots the predicted point on the graph

    Args:
        model (LinearRegression): A trained Linear Regression model
        entry_widget (tk.Entry):Tkinter input field
        output_label (tk.Label): TKinter output label
        axs (list): The matplotlib axes returned from the plot_data function
        canvas (FigureCanvasTkAgg): Canvas widget containing the plots
    """

    global model, axs, canvas

    try:
        # Get user input and predict price using scikit-learn
        size = float(entry_widget.get())
        price = model.predict([[size]])
        # Update output label
        output_label.config(text=f"The predicted price for a house with {size} sqft is: ${price[0]:.2f}")
        # Plot predicted point
        plot_prediction_point(axs, canvas, size, price)
    except ValueError:
        output_label.config(text="Invalid input. Please enter a valid number.")

def load_csv():
    """
    Opens a file dialog to select a CSV file containing housing data, sanitizes it and loads it into a pandas dataframe
        Retrains the Linear Regression model with the new data
        Updates the plots with the new data
    The function expects the CSV to have two columns:
        size: Numerical values representing the size of the house in square feet
        price: Numerical values representing the price of the house

    Args:
        N/A

    Globals Modified:
        model: The Linear Regression model trained on the new data
        fig: The matplotlib figure containing the plots
        axs: The matplotlib axes returned from the plot_data function
        canvas: Canvas widget containing the plots
        toolbar: Interactive toolbar for features like pan, zoom, etc
        plot_frame: TKinter frame containing the plots

    Raises:
        messagebox.showerror(): Shows error message for invalid CSV's or other exceptions
    """
    global model, fig, axs, canvas, toolbar, plot_frame, coef_label, intercept_label, r2_label

    # Open a file dialog to select a CSV file
    file_path = filedialog.askopenfilename(
        title="Select CSV File",
        filetypes=[("CSV Files", "*.csv")]
    )

    if not file_path:
        return 
    
    try:
            # clear the old plot canvas
        if canvas is not None:
            canvas.get_tk_widget().destroy()
            canvas = None

        # close the old figure to free up memory
        if fig is not None:
            plt.close(fig)
            fig = None

        # destroy the old toolbar
        if toolbar is not None:
            toolbar.destroy()
            toolbar = None

        # clear all widgets in the plot_frame
        if plot_frame.winfo_exists():    
            for widget in plot_frame.winfo_children():
                widget.destroy()

        data = pd.read_csv(file_path)
        # extract and sanitize data
        if 'size' not in data.columns or 'price' not in data.columns:
            messagebox.showerror("Error! Invalid CSV", "CSV must contain 'size' and 'price' columns.")
            return
        # convert size and price columns to numeric values and drop any rows with missing values
        data['size'] = pd.to_numeric(data['size'], errors='coerce')
        data['price'] = pd.to_numeric(data['price'], errors='coerce')
        data = data.dropna(subset=['size', 'price'])
        # validate non-empty and non-negative data
        if data.empty:
            messagebox.showerror("Error! Invalid CSV", "CSV must contain non-empty 'size' and 'price' columns containing only numeric values.")
            return
        if data['size'].min() < 0 or data['price'].min() < 0:
            messagebox.showerror("Error! Invalid CSV", "CSV must contain non-negative and non-zero 'size' and 'price' columns.")
            return
        
        # extract the data for regression
        x = data['size']
        y = data['price']
        
        # retrain model
        model = LinearRegression()
        model.fit(x.values.reshape(-1, 1), y.values)

        y_pred = model.predict(x.values.reshape(-1, 1))
        
        coef, intercept, r2 = calc_model(y, y_pred, model)

        # update output labels
        coef_label.config(text=f"The coefficient is the slope. \nIt tells you how much the predicted price \nchanges for each additional square foot. \nYour coefficient is: {coef}")
        intercept_label.config(text=f"The intercept is the y-intercept. It is the predicted price \nwhen the square footage is 0. \nYour intercept is: {intercept}")
        r2_label.config(text=f"R^2 score is a measure of how well \nthe model fits the data. \nYour R^2 score is: {r2}")

        # group for stackplot
        grouped = data.groupby('size')['price']
        min_prices = grouped.min()
        mean_prices = grouped.mean()
        max_prices = grouped.max()
        sizes = min_prices.index
        layers = [
            min_prices,                 # bottom layer
            mean_prices - min_prices,   # middle layer
            max_prices - mean_prices    # top layer
            ]

        # plot the new data
        canvas, fig, axs = plot_data(data, sizes, layers, model=model, master=plot_frame)

    except Exception as e:
        # show error as a message box
        messagebox.showerror("Error Loading CSV", str(e))

def calc_model(y_test, y_pred, model):
    # find and return the coefficient, intercept, and R2 score
    coef = model.coef_[0]
    intercept = model.intercept_
    r2 = r2_score(y_test, y_pred)
    return coef, intercept, r2
    



def close():
    quit()


def main():
    # load sample data
    file_path = 'housing_data.csv'
    data = load_data(file_path)
    if data is None:
        print("Failed to load data.")
        return

    # extract the data and group it to be plotted
    x = data['size']
    y = data['price']
    grouped = data.groupby('size')['price']
    min_prices = grouped.min()
    mean_prices = grouped.mean()
    max_prices = grouped.max()
    sizes = min_prices.index
    # use this for stackplot to stack data in correct layered order
    layers = [min_prices, mean_prices - min_prices, max_prices - mean_prices]

    # train model
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model = train_model(x_train, y_train)
    y_pred = model.predict(x_test.values.reshape(-1, 1))

    # create tkinter window and title it
    root = tk.Tk()
    root.title("Housing Price Prediction")
    
    # Header and subheader text
    title = tk.Label(root, text="Housing Price Prediction Model", font=("Arial", 32))
    title.pack()

    label = tk.Label(root, text="*The sample data for this model uses housing data from the Wilmington, NC area to \npredict the price of houses based on their square footage.", font=("Arial", 14))
    label.pack()
    
    # create a frame to hold the plots
    global plot_frame    
    plot_frame = tk.Frame(root)
    plot_frame.pack(fill="both", expand=True, padx=10, pady=10)
    
    plot_stats_frame = tk.Frame(root)
    plot_stats_frame.pack(fill="both", expand=True, padx=10, pady=10) 

    # plot the sample data
    canvas, fig, axs = plot_data(data, sizes, layers, model=model, master=plot_frame)
    
    coef, intercept, r2 = calc_model(y_test, y_pred, model)
    
    global coef_label
    coef_label = tk.Label(plot_stats_frame, text=f"The coefficient is the slope. \nIt tells you how much the predicted price \nchanges for each additional square foot. \nYour coefficient is: {coef}", font=("Arial", 14))
    coef_label.pack(padx=10, pady=10)

    global intercept_label
    intercept_label = tk.Label(plot_stats_frame, text=f"The intercept is the y-intercept. It is the predicted price \nwhen the square footage is 0. \nYour intercept is: {intercept}", font=("Arial", 14))
    intercept_label.pack(side=tk.RIGHT, padx=10, pady=10)
    
    global r2_label
    r2_label = tk.Label(plot_stats_frame, text=f"R^2 score is a measure of how well \nthe model fits the data. \nYour R^2 score is: {r2}", font=("Arial", 14))
    r2_label.pack(side=tk.LEFT, padx=10, pady=10)

    # Create a frame to hold the prediction form and put it on the left
    prediction_frame = tk.Frame(root)
    prediction_frame.pack(side=tk.LEFT, padx=10, pady=10)
    
    predict_label = tk.Label(prediction_frame, text="Now try for yourself!", font=("Arial", 24))
    predict_label.pack(pady=10)

    input_label = tk.Label(prediction_frame, text="Please enter the square footage of the house you want to predict the price for:", font=("Arial", 14))
    input_label.pack(pady=10)

    sqft_entry = tk.Entry(prediction_frame, width=35, font=("Arial", 16))
    sqft_entry.pack()

    prediction_label = tk.Label(prediction_frame, text="", font=("Arial", 16))
    prediction_label.pack(side=tk.TOP, padx=10, pady=10)
    # Create a button to predict the price and have it send the users input to the predict_price function
    predict_button = tk.Button(prediction_frame, text="Predict", command=lambda: predict_price(sqft_entry, prediction_label))
    predict_button.pack(padx=10, pady=10)

    # Create a frame to hold the upload file button and put it on the right
    upload_frame = tk.Frame(root)
    upload_frame.pack(side=tk.RIGHT, padx=10, pady=10)
    
    upload_file_label = tk.Label(upload_frame, text="Upload your own CSV file:", font=("Arial", 20))
    upload_file_label.pack(side=tk.TOP, padx=10, pady=10)

    explain_file_label = tk.Label(upload_frame, text="Ensure your file has only two columns named: size and price. \nUploading a file will retrain the model and show your data on the graphs.", font=("Arial", 12))
    explain_file_label.pack(side=tk.TOP, padx=10, pady=10)

    upload_file_button = tk.Button(upload_frame, text="Upload CSV", command=lambda: load_csv())
    upload_file_button.pack(padx=10, pady=10)

    # put a close button at the bottom that cleanly exits the program
    close_frame = tk.Frame(root)
    close_frame.pack(side=tk.BOTTOM, padx=10, pady=10)
    root.button = tk.Button(close_frame, text="Close", command=close)
    root.button.pack(pady=10)

    root.mainloop()


if __name__ == "__main__":
    main()

