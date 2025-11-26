# Housing Price Prediction Model

This project is a desktop application built with Python, Tkinter, Matplotlib, and scikit-learn. It loads housing data from a CSV file, trains a linear regression model, and displays interactive graphs that help users visualize how square footage relates to home prices.

The included sample dataset uses housing data from the Wilmington, NC area. Users can also upload their own CSV files to retrain the model and see updated plots.

**Features**

- Load housing data from CSV files
- Automatically sanitize data (numeric conversion, missing values, negative data checks)
- Train a linear regression model using scikit-learn

**Display:**

- A scatterplot with regression line
- A stackplot showing minimum, mean, and maximum price ranges
- View coefficient, intercept, and R² score
- Predict housing prices using user-provided square footage
- Upload custom datasets to retrain and visualize new results
- Fully interactive Matplotlib toolbar (zoom, pan, save, etc.)

**Requirements**

This project requires Python 3.10+ and the libraries listed in requirements.txt.
To install dependencies, run:

```pip install -r requirements.txt```

**Running the Program**

1. Clone or download this repository.
2. Ensure housing_data.csv is in the same directory as the script (or upload your own file once the program is running).
3. Install dependencies.
4. Run the program (you may need to use python3 instead of python):
```python main.py```

**CSV Format Requirements**

#### When uploading your own dataset, the CSV file must contain exactly two columns:

- size:

        Square footage of the home (numeric, non-negative)

- price:
        
        Home price in dollars (numeric, non-negative)

#### The program will automatically:

- Convert both columns to numeric values
- Remove rows with invalid data
- Reject files with missing or negative values

**How the Model Works**

The program uses scikit-learn's `LinearRegression` to estimate a simple linear model:

```price = (coefficient * size) + intercept```

The UI displays:

- Coefficient: The slope, meaning how much predicted price increases per additional square foot
- Intercept: The predicted price at zero square feet
- R² Score: How well the model fits your dataset
- Updated graphs in real time when you upload a new CSV.

**Notes**

- If you upload a large or messy dataset, preprocessing may cause some rows to be dropped.
- The stackplot shows three layers: minimum price, mean price above minimum, and maximum price above mean, grouped by square footage.
- The application embeds Matplotlib directly into the Tkinter interface, so the charts are interactive.