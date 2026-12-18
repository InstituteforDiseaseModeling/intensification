""" GenerateStateSummary.py

This script takes about 20 min to run on a laptop, but generates a PDF of model 
outputs by state, calling VisualizeInputs.py, TransmissionModel.py, OutOfSampleTest.py, 
and SIAImpactPosteriors.py as subprocesses, then compiling the serialized results. 

It also compiles SIA posterior distributions into a serialized dataset for analysis."""
import os
import sys
import methods

## Standard stuff
import pandas as pd
import matplotlib.pyplot as plt

## For making a PDF of plots
from matplotlib.backends.backend_pdf import PdfPages

## For launching the modeling scripts for a given state.
import pickle
import subprocess

def run_script(script,state,capture=True):
    """ Run one of the modeling scripts for a state with this Python interpreter,
    raising an error (with the script's error output) if it fails, so that stale
    figures or pickles from the previous state are never used. """
    out = subprocess.run([sys.executable,script,state,"-s"],
                         capture_output=capture,text=True)
    if out.returncode != 0:
        raise RuntimeError("{} failed for {}:\n{}".format(script,state,out.stderr))
    return out

if __name__ == "__main__":

    ## Get the list of southern states
    s_and_r = pd.read_csv(os.path.join("_data",
                          "states_and_regions.csv"),
                          index_col=0).sort_values(["region","state"])
    states = s_and_r.loc[s_and_r["region"].str.startswith("south"),
                        "state"].reset_index(drop=True)

    ## Loop over states, fit models, compile results,
    ## and create a book of plots.
    sia_dists = {}
    hidden_states = {}
    with PdfPages(os.path.join("_plots","state_models_summary.pdf")) as book:
        
        ## Loop over states
        print("\nLooping over states...")
        for i, state in states.items():

            print("Model construction for {} ({}/{})...".format(state.upper(),i+1,len(states)))
            run_script("VisualizeInputs.py",state,capture=False)
            model_out = run_script("TransmissionModel.py",state)
            test_out = run_script("OutOfSampleTest.py",state)
            post_out = run_script("SIAImpactPosteriors.py",state)

            ## Check for convergence across the three model scripts (fit to different time
            ## windows in some cases)
            if "Success = False" in model_out.stdout:
                raise RuntimeError("{} full time model didn't converge!".format(state))
            if "Success = False" in test_out.stdout:
                raise RuntimeError("{} out of sample testing model didn't converge!".format(state))
            if "Success = False" in post_out.stdout:
                raise RuntimeError("{} efficacy posterior model didn't converge!".format(state))

            ## Add a page for each figure, labeled with the state's name
            for name in ["model_inputs","model_overview","out_of_sample","sia_conditional_dists"]:
                with open(os.path.join("pickle_jar","{}.fig.pickle".format(name)),"rb") as f:
                    fig = pickle.load(f)
                fig.text(0.01,0.01,state.title(),
                         ha="left",va="bottom",fontsize=36)
                book.savefig(fig)
                plt.close(fig)

            ## Finally get the SIA efficacy posterior, which you read in
            ## and compile with the other estimates, then delete the temporary
            ## file associated with this state.
            file = os.path.join("pickle_jar",
                "{}_sias.pkl".format(state.replace(" ","_")))
            sia_dists[state] = pd.read_pickle(file)
            os.remove(file)

            ## And do the same for the S_t and I_t estimates
            file = os.path.join("pickle_jar",
                "{}_traj.pkl".format(state.replace(" ","_")))
            hidden_states[state] = pd.read_pickle(file)
            os.remove(file)

        ## Set some PDF metadata
        d = book.infodict()
        d["Title"] = "Measles transmission models for S. Nigeria"
        d["CreationDate"] = pd.to_datetime("today")
    
    ## Put it all together and save
    sia_dists = pd.concat(sia_dists.values(),axis=0)\
             .reset_index(drop=True)
    print("\nSaving the SIA posteriors:")
    print(sia_dists)
    sia_dists.to_pickle(
        os.path.join("pickle_jar","sia_dists_by_state.pkl")
        )

    ## And for S_t and I_t
    hidden_states = pd.concat(hidden_states.values(),
                    keys=hidden_states.keys())
    print("\nSaving the susceptibility and prevalence estimates:")
    print(hidden_states)
    hidden_states.to_pickle(
        os.path.join("pickle_jar","hidden_states_by_state.pkl")
        )