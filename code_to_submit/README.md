# higgs-predictor
Higgs Boson Predictor - for EPFL's CS433 project

List and description of main files
- run.py creates the csv file of our final predictions using the DS model. To run, `cd` to the home directory and run the command `python run.py` from the commandline
- implementations.py contains the requested functions from the labs
- data_exploration.ipynb is a jupyter notebook which contains correlation plots, distribution plots and scatterplot grids as detailed in the report
- class_weights_examination.ipynb is a jupyter notebook which contains the statistics regarding our discussion on class weights in the report
- feature_selection_model.ipynb is a jupyter notebook which creates csv predictions from the FS model and also generates all the cross validation stats for the model stated in the report
- helpers.py contains frequently used functions which are imported in our other files
