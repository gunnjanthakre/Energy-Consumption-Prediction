library(dplyr)
library(ggplot2)
library(gridExtra)
library(forcats)
library(caret)


data=read.csv("C:\\Users\\ishab\\OneDrive\\Desktop\\ds assignment datasets\\global-data-on-sustainable-energy (1).csv")

#show the number of rows and columns in data
dim(data)

#structure of data
str(data)

#display the names of all columns
colnames(data)

#display first 5 rows of the data
head(data,5)

#SUMMARY(min,max,quartiles,missing values)
summary(data)


# Count the number of duplicated rows
sum(duplicated(data))

#removing unnecessary columns
data <- data %>% 
  select(-Latitude, -Longitude) %>%as.data.frame()


# Create the line plot for CO2 emissions
ggplot(data, aes(x = Year, y = Value_co2_emissions_kt_by_country)) +
  stat_summary(fun = sum, geom = "line", color = "blue") +
  labs(title = "Temporal Trends in CO2 Emissions (2000-2020)", x = "Year", y = "CO2 Emissions (kt)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))  # Center the title

#Top 5 countries with highest average co2 emissions
# Grouping by country and calculating the average CO2 emissions
average_co2_emission_by_country <- data %>%
  group_by(Entity) %>%
  summarize(mean_co2_emission = mean(Value_co2_emissions_kt_by_country, na.rm = TRUE))

# Getting top 5 countries by average CO2 emissions
top_5_countries <- average_co2_emission_by_country %>%
  top_n(5, mean_co2_emission) %>%
  arrange(desc(mean_co2_emission))

# Plotting
ggplot(top_5_countries, aes(x = fct_reorder(Entity, mean_co2_emission), y = mean_co2_emission)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  labs(x = "Country", y = "Average CO2 Emissions (kT x 1e6)", title = "Top 5 Countries with Highest Average CO2 Emissions") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  coord_flip() # Flip coordinates if needed for better readability

# Calculate the percentage of missing values for each column
missing_values <- colSums(is.na(data)) / nrow(data) * 100

# Convert it to a dataframe for plotting
missing_data <- data.frame(
  Column = names(missing_values),
  Percentage = missing_values
)

# Sort the data by percentage in descending order
missing_data <- missing_data %>%
  arrange(desc(Percentage))

# Plot using ggplot2
ggplot(missing_data, aes(x = reorder(Column, Percentage), y = Percentage)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  coord_flip() +
  labs(title = "Percentage of Missing Values in Each Column",
       x = "Columns",
       y = "Percentage of Missing Values") +
  theme_minimal(base_size = 15)

#column wise missing values
print(colSums(is.na(data)))

#total missing values
print(sum(is.na(data)))


# Histograms of numeric data using ggplot2
library(gridExtra)

# Select numeric columns
numeric_columns <- data[, sapply(data, is.numeric)]

# Check if there are any numeric columns
if (ncol(numeric_columns) > 0) {
  # Create an empty list to store individual plots
  plot_list <- list()
  
  # Loop through numeric columns and create histograms
  for (column in colnames(numeric_columns)) {
    p <- ggplot(data, aes_string(x = column)) +
      geom_histogram(aes(y = ..density..), fill = 'blue', alpha = 0.7, bins = 30) +
      geom_density(color = 'red') +
      labs(title = paste('Histogram of', column), x = column, y = 'Frequency') +
      theme_minimal()
    
    # Add plot to the list
    plot_list[[length(plot_list) + 1]] <- p
  }
  
  # Adjust the number of columns in the grid based on the number of plots
  ncol <- 3  # Number of columns for the grid
  nrow <- ceiling(length(plot_list) / ncol)  # Calculate rows needed
  
  # Arrange plots in a grid
  grid.arrange(grobs = plot_list, ncol = ncol)
} else {
  print("No numeric columns available for plotting.")
}

#model building with full data taking a lot of time so we limit the data
data <- data[data$Entity == "India", ]

# Feature selection including additional features
features <- data %>% select(Year, Access_to_electricity, gdp_per_capita, 
                            Financial_flow_.to_developing_countries_.,
                            Renewable_electricity_generating_capacity_per_capita, 
                            Electricity_from_fossil_fuels_TWh)
target <- data$Primary_energy_consumption_per_capita_kWh

# Impute missing values with the mean for numeric columns
features <- features %>% mutate(across(everything(), ~ ifelse(is.na(.), median(., na.rm = TRUE), .)))

# Split the data
set.seed(42)  # For reproducibility
train_index <- createDataPartition(target, p = 0.8, list = FALSE)
X_train <- features[train_index, ]
y_train <- target[train_index]
X_test <- features[-train_index, ]
y_test <- target[-train_index]
# Function to calculate Gini impurity using Taylor series
calculate_gini_taylor <- function(data, target) {
  # Calculate the class probabilities (proportions)
  class_counts <- table(data[[target]])
  class_probabilities <- class_counts / sum(class_counts)
  
  # Calculate Gini impurity using a Taylor series approximation
  gini_impurity <- 1 - sum(class_probabilities^2)  # Standard Gini impurity
  
  return(gini_impurity)
}

# Function to calculate the information gain using Maclaurin-based entropy
calculate_information_gain_entropy <- function(data, feature, target) {
  entropy_before_split <- calculate_entropy(data, target)  # Calculate entropy before split
  unique_values <- unique(data[[feature]])  # Get unique values of the feature
  
  weighted_entropy_after_split <- 0
  for (value in unique_values) {
    subset_data <- data[data[[feature]] == value, ]  # Split data based on feature value
    subset_entropy <- calculate_entropy(subset_data, target)  # Calculate entropy for subset
    weighted_entropy_after_split <- weighted_entropy_after_split + 
      (nrow(subset_data) / nrow(data)) * subset_entropy  # Weighted entropy of the split
  }
  
  information_gain <- entropy_before_split - weighted_entropy_after_split  # Information gain (higher is better)
  return(information_gain)
}

# Function to calculate entropy using Maclaurin series approximation
calculate_entropy <- function(data, target) {
  class_counts <- table(data[[target]])
  class_probabilities <- class_counts / sum(class_counts)
  entropy <- -sum(class_probabilities * log2(class_probabilities + 1e-9))  # Add small value to avoid log(0)
  return(entropy)
}

# Function to build a decision tree using Gini impurity and information gain from Maclaurin entropy
build_tree_hybrid <- function(data, features, target, max_depth = 10, depth = 0) {
  if (depth == max_depth || nrow(data) < 2) {
    return(mean(data[[target]]))  # Leaf node: return the mean of the target
  }
  
  best_split <- NULL
  best_information_gain <- -Inf
  best_left_data <- NULL
  best_right_data <- NULL
  
  # Iterate through all features and calculate information gain using both criteria
  for (feature in features) {
    gini_information_gain <- calculate_information_gain_gini(data, feature, target)
    entropy_information_gain <- calculate_information_gain_entropy(data, feature, target)
    
    # Use the best information gain (whichever is higher between Gini and Entropy)
    information_gain <- max(gini_information_gain, entropy_information_gain)
    
    # If this feature gives a better split, update
    if (information_gain > best_information_gain) {
      best_information_gain <- information_gain
      split_value <- median(data[[feature]])  # Use median value to split the data
      left_data <- data[data[[feature]] < split_value, ]  # Split data into two subsets
      right_data <- data[data[[feature]] >= split_value, ]
      
      # Store the best split
      best_split <- list(feature = feature, split_value = split_value)
      best_left_data <- left_data
      best_right_data <- right_data
    }
  }
  
  if (is.null(best_split)) {
    return(mean(data[[target]]))  # If no split is found, return the mean (leaf node)
  }
  
  # Recursively build left and right subtrees
  left_tree <- build_tree_hybrid(best_left_data, features, target, max_depth, depth + 1)
  right_tree <- build_tree_hybrid(best_right_data, features, target, max_depth, depth + 1)
  
  return(list(split = best_split, left = left_tree, right = right_tree))
}

# Function to create a bootstrap sample
create_bootstrap_sample <- function(data) {
  n <- nrow(data)
  indices <- sample(1:n, n, replace = TRUE)
  return(data[indices, ])
}

# Manual Random Forest using hybrid decision trees (Gini and Entropy-based splitting)
manual_random_forest_hybrid <- function(data, features, target, ntree = 100, max_depth = 10) {
  trees <- list()
  
  # Create trees using hybrid splitting (Gini and Entropy)
  for (i in 1:ntree) {
    bootstrap_sample <- create_bootstrap_sample(data)
    tree <- build_tree_hybrid(bootstrap_sample, features, target, max_depth)
    trees[[i]] <- tree
  }
  
  return(trees)
}

# Function to aggregate predictions from trees
predict_forest <- function(trees, new_data) {
  predictions <- sapply(1:nrow(new_data), function(i) {
    preds <- sapply(trees, function(tree) predict_tree_hybrid(tree, new_data[i, ]))
    return(mean(preds, na.rm = TRUE))  # Average predictions for regression
  })
  return(predictions)
}

# Function to predict for a given tree
predict_tree_hybrid <- function(tree, new_data) {
  if (is.numeric(tree)) {
    return(tree)  # Leaf node, return the mean
  }
  
  # Traverse the tree
  split <- tree$split
  if (new_data[[split$feature]] < split$split_value) {
    return(predict_tree_hybrid(tree$left, new_data))
  } else {
    return(predict_tree_hybrid(tree$right, new_data))
  }
}

# Prepare training data
train_data <- data.frame(cbind(X_train, target = y_train))

# Train the manual Random Forest model using hybrid splitting (Gini and Entropy)
trees <- manual_random_forest_hybrid(train_data, features = colnames(X_train), target = "target", ntree = 100)

# Make predictions on the test set
predictions <- predict_forest(trees, X_test)

# Evaluate the model
mae <- mean(abs(y_test - predictions))  # Mean Absolute Error
r_squared <- cor(y_test, predictions)^2  # R-squared

# Output evaluation results
cat("Mean Absolute Error:", mae, "\n")
cat("R-squared:", r_squared, "\n")

# Step 2: Predict on random values
set.seed(42)  # For reproducibility of random values
random_values <- data.frame(
  Year = sample(2000:2030, 10, replace = TRUE),
  Access_to_electricity = runif(10, min = 0, max = 100),  # Random values between 0 and 100
  gdp_per_capita = runif(10, min = 0, max = 50000),  # Random values for GDP per capita
  Financial_flow_.to_developing_countries_. = runif(10, min = 0, max = 1000),  # Random values
  Renewable_electricity_generating_capacity_per_capita = runif(10, min = 0, max = 100),  # Random values
  Electricity_from_fossil_fuels_TWh = runif(10, min = 0, max = 500)  # Random values
)

# Make predictions on random values
random_predictions <- predict_forest(trees, random_values)

# Output random predictions
result <- data.frame(random_values, Predicted_Consumption = random_predictions)
print(result)