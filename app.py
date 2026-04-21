import streamlit as st
import pandas as pd

teams=['Royal Challengers Bangalore','Delhi Daredevils','Mumbai Indians',
 'Kings XI Punjab','Kolkata Knight Riders','Sunrisers Hyderabad',
 'Rajasthan Royals','Chennai Super Kings','Deccan Chargers',
 'Delhi Capitals']

cities=['Hyderabad','Bangalore','Mumbai','Indore','Kolkata','Delhi','Chandigarh',
 'Jaipur','Chennai','Cape Town','Port Elizabeth','Durban','Centurion',
 'East London','Johannesburg','Kimberley','Bloemfontein','Ahmedabad',
 'Cuttack','Nagpur','Dharamsala','Visakhapatnam','Pune','Raipur','Ranchi',
 'Abu Dhabi','Sharjah','Mohali','Bengaluru']

import pickle
pipe=pickle.load(open("IPL_predictor.pkl","rb"))
st.title("IPL WIN PREDICTOR")

col1, col2 = st.columns(2)

with col1:
    batting_team=st.selectbox("Select the batting team",sorted(teams))

with col2:
    balling_team=st.selectbox("Select the balling team",sorted(teams))


selected_city=st.selectbox("Select host city",sorted(cities))

target=st.number_input("Target")

col3,col4,col5=st.columns(3)

with col3:
    score=st.number_input("Score")

with col4:
    overs=st.number_input("Overs completed")

with col5:
    wickets=st.number_input("wickets out")

if st.button("Predict Probability"):
    runs_left=target-score
    balls_left=120-(overs*6)
    wickets=10-wickets
    crr=score/overs
    rrr=(runs_left*6)/balls_left

    input_df=pd.DataFrame({"batting_team":[batting_team],"balling_team":[balling_team],"city":[selected_city],"runs_left":[runs_left],"balls_left":[balls_left],"wicket_left":[wickets],"target":[target],"crr":[crr],"rrr":[rrr]})
    result=pipe.predict_proba(input_df)
    loss=result[0][0]
    win=result[0][1]
    st.header(batting_team + "-" + str(round(win*100)) + "%")
    st.header(balling_team + "-" + str(round(loss*100)) + "%")

    
