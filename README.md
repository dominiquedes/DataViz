# DataViz

Upload a CSV and get back a page of charts and basic analysis, without writing any code. DataViz is a Flask app that works out what kind of data is in each column and picks the charts to match.

![Correlation heatmap generated from a cars dataset](docs/correlation-heatmap.png)

## What you get

- **Number columns:** a histogram and box plot with the mean, median, standard deviation and skewness
- **Text columns:** a bar chart of the 10 most common values and a pie chart of the top 5
- **Correlation heatmap:** how strongly each pair of number columns moves together
- **PCA:** all the number columns reduced to a two-dimensional scatter plot
- **K-means clustering:** groups of similar rows, with an elbow plot showing how the error falls as clusters are added

![K-means clusters and elbow plot for the Old Faithful geyser dataset](docs/kmeans-clusters.png)

## How it works

1. pandas reads the uploaded file.
2. The app drops rows with outliers, meaning values more than 1.5 times the interquartile range outside the middle half of a column.
3. scikit-learn runs PCA on standardized data, and runs K-means with between 2 and 5 clusters.
4. Matplotlib and Seaborn draw the charts, which are placed directly in the results page. The uploaded file is read in memory and isn't saved.

## Limits

- Rows with a missing number are dropped along with the outliers, so a file with many gaps can lose a lot of data.
- K-means runs on unscaled values. Columns with large numbers have more influence on the clusters.
- PCA needs at least two number columns.

## Built with

Python, Flask, pandas, scikit-learn, Matplotlib, Seaborn, Bootstrap

## Run it

```bash
git clone https://github.com/dominiquedes/DataViz.git
cd DataViz
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and upload a CSV. If you need one to try, `python tips.py` creates `tips.csv`, a small restaurant dataset.

The analysis code is all in `app.py`. There is also a [demo video](static/demo%20-%20data%20viz.mp4).
