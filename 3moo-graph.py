# import matplotlib as plt
import numpy as np
import pandas as pd
import plotly.express as px
# could use bokeh for large datasets
import argparse
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(description="CSV filepath argument and string of  objective header strings")
parser.add_argument("--filepath", type=str, required=True, help="Filepath for the csv. Include the .csv extension.")
parser.add_argument("--obj", type=str, required=True, help="String of space-separated column headers that correspond to the three objectives.")
# Note should expand functionality to tsv later. 
# Add toggleable color hex code choices 
# And toggleable output img location.
# Later create generalizable script: nmoo-graph.py, which takes **kwargs

args = parser.parse_args() 
# validate args
csvpath = args.filepath # no validation needed...
objs = (args.obj).split(" ") # Parse the objective headers.

if (len(objs) != 3): # check objs count
    raise SystemExit("--obj must be 3 objectives.")
for o in objs: # check objective headers are valid stirngs
    if (o == ""):
        raise SystemExit("One objective was not formatted properly.")
obj1, obj2, obj3 = objs # all good

csv = pd.read_csv(csvpath) # create the pandas df

# these objectives are series objects from pd
h1 = csv[obj1]
h2 = csv[obj2]
h3 = csv[obj3]

plt.xlabel(str(h1.name))
plt.ylabel(str(h2.name))
plt.legend()
plt.scatter(h1, h2, c=h3, cmap='viridis', s=100)
plt.colorbar(label='DDG score of mutation')
plt.show()


# Plotly graphing 
#first parameter is a pandas df
fig = px.scatter(
    csv, x=str(h1.name), y=str(h2.name), color=str(h3.name),
    color_continuous_scale="Viridis", range_color=[3, 5], width=800, height=450,
)
#labels={"distance_km": "Distance (km)", "climb_m": "Elevation gain (m)", "rating": "Rating"}
fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color="white")))
fig.show()


fig.add_vline(x=2.5, line_width=3, line_dash="dash", line_color="green")


# normalize the scores 
# Estimate ideal (minimum) and nadir (maximum) points from the Pareto front


'''
ideal1 = h1.min() 
nadir1 = h1.max()


# 1. Estimate ideal (minimum) and nadir (maximum) points from the Pareto front
approx_ideal = F.min(axis=0)
approx_nadir = F.max(axis=0)

# 2. Normalize F to [0, 1]
F_normalized = (F - approx_ideal) / (approx_nadir - approx_ideal)


# 2. Normalize F to [0, 1]
F_normalized = (F - approx_ideal) / (approx_nadir - approx_ideal)


'''

