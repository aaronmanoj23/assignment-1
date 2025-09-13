#-------------------------------------------------------------------------
# AUTHOR: Aaron Manoj
# FILENAME: decision_tree.py
# SPECIFICATION: Build and display a decision tree for the contact_lens dataset
# FOR: CS 4210 - Assignment #1
# TIME SPENT: 2 Hours
#-----------------------------------------------------------*/

#importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv

db = []
X = []
Y = []

#reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
    reader = csv.reader(csvfile)
    for i, row in enumerate(reader):
        if i > 0:  # skipping the header
            db.append(row)

# dictionaries to encode categorical values into integers
age_dict = {"Young": 1, "Prepresbyopic": 2, "Presbyopic": 3}
spectacle_dict = {"Myope": 1, "Hypermetrope": 2}
astigmatism_dict = {"No": 1, "Yes": 2}
tear_dict = {"Reduced": 1, "Normal": 2}
class_dict = {"No": 0, "Yes": 1}

# encode features into numbers
for row in db:
    X.append([
        age_dict[row[0]],
        spectacle_dict[row[1]],
        astigmatism_dict[row[2]],
        tear_dict[row[3]]
    ])
    Y.append(class_dict[row[4]])

# fitting the decision tree to the data using entropy as impurity measure
clf = tree.DecisionTreeClassifier(criterion='entropy')
clf = clf.fit(X, Y)

# plotting the decision tree
tree.plot_tree(
    clf,
    feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'],
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True
)
plt.show()

