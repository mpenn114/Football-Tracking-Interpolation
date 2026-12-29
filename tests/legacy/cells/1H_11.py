def Ndist(x,mu,sigma):

    return np.sum(-(np.square(x-mu))/(2*(sigma**2)) - np.log((sigma**2)))



def Predict(all_positions,all_times,curr_frame,all_exog):
    if len(all_positions) > 100:
        all_positions = all_positions[-100:]
        all_times = all_times[-100:]
        curr = 100
        all_exog = all_exog[curr_frame-100:]
    else:
        curr = curr_frame
    models = [results_x,results_y]
    outputs = np.zeros((20,2,2))
    for m in range(20):
        for k in range(2):
            p = all_positions[:curr,m,k]
            t = all_times[:curr,m]
            exog = all_exog[:curr,k]
            p_smoothed = np.zeros(curr)
            t[t==-10] = 0
            discretes = np.arange(len(t)).astype(int)
            t = np.append(-50,t)
            p_filt= p[t[1:] != t[:-1]]
            
            
            
            t_filt = t[1:][t[1:] != t[:-1]]
            d_filt =discretes[t[1:] != t[:-1]]
            if len(p) > 1:
                index = np.max(np.arange(len(p_smoothed))[t[1:] != t[:-1]])
                
                
                if curr - index > 1:
                
                    for n in range(len(p_filt)-1):
                        p_smoothed[int(d_filt[n]):int(d_filt[n+1])] = np.linspace(p_filt[n],p_filt[n+1],int(d_filt[n+1] - d_filt[n]))
                    p_smoothed[int(d_filt[len(p_filt)-1])] = p_filt[len(p_filt)-1]
                    if len(p_smoothed) > 1 and index > 1:
                        pred_results = models[k].apply(p_smoothed[:index+1],exog=exog[:index+1])

                        preds = pred_results.get_prediction(start=index, end=curr,exog = all_exog[index+1:curr+1,k])

                        outputs[m,k,0] = preds.predicted_mean[-1]
                        outputs[m,k,1] = preds.se_mean[-1]
                        #if curr - index == 1:
                        #    print(p_smoothed[:index+1])
                        #    print(p_filt[-1])
                        #    print(curr-index)
                        #    print(outputs[m,k,0])
                        #    print('_____________________________________________')
                    else:
                        outputs[m,k,0] = p[-1]
                        outputs[m,k,1] = (curr-index)*4
                else:
                    outputs[m,k,0] = p[-1]
                    outputs[m,k,1] = (curr-index)*4
            else:

                outputs[m,k,0] = p[-1]
                outputs[m,k,1] = (curr_frame+1)*4
    return outputs


initialise = True




curr_positions = np.zeros((22,2))
curr_times = (-10)*np.ones(22)

all_positions = np.zeros((15000,22,2))
all_times = np.zeros((15000,22))
true_times = np.zeros((15000,22))
visible = np.zeros((15000,22))
all_exog = np.zeros((15000,2))
for dat_num in range(min(15000,int(np.around(len(h_outfielders)/frames_per))-2)):
    frame = frames_per*dat_num
    tlocs,tkeep,olocs,okeep,b_pos = Filter_Positions(frame)
    all_exog[dat_num] = b_pos
all_exog = gaussian_filter(all_exog,sigma=4)
for dat_num in tqdm(range(min(15000,int(np.around(len(h_outfielders)/frames_per))-2))):
    frame = frames_per*dat_num
    t =dat_num*frames_per/25
    
    tlocs,tkeep,olocs,okeep,b_pos = Filter_Positions(frame)
    
    if initialise:
        for n,loc in enumerate(tlocs):
            curr_positions[n] = loc
            curr_times[n] = 0
            visible[dat_num,n] = 1
        other_ys = np.linspace(0,80,(10-n+2))
        
        xloc = np.mean(curr_positions[:n,0])
        if xloc > 60:
            newx = 90
        else:
            newx = 30
        
        for m in range(n,10):
            curr_positions[m] =[newx,other_ys[m-n+1]]
            curr_times[m] = - 10


        for n,loc in enumerate(olocs):
            curr_positions[n+10] = loc
            curr_times[n+10] =  0
            visible[dat_num,n+10] = 1
        xloc = np.mean(curr_positions[10:10+n,0])
        if xloc > 60:
            newx = 90
        else:
            newx = 30
        other_ys = np.linspace(0,80,(10-n+2))
        for m in range(n,10):
            curr_positions[m+10] =[newx,other_ys[m-n+1]]
            curr_times[m+10] =  - 10



        if len(tkeep) > 0:
            curr_positions[20] = tkeep
            visible[dat_num,20] = 1
        else:
            curr_positions[20] = [10,40]

        if len(okeep) > 0:
            curr_positions[21] = okeep
            visible[dat_num,21] = 1
        else:
            curr_positions[21] = [110,40]
        initialise = False
        all_positions[dat_num] = curr_positions
        all_times[dat_num] = curr_times
        true_times[dat_num] = 0
        dat_num += 1
        

        continue




    outputs = Predict(all_positions[:dat_num],all_times[:dat_num],dat_num,all_exog)

    dists = np.zeros((10,len(tlocs)))
    for n in range(10):
        for m in range(len(tlocs)):
            dists[n,m] = Ndist(tlocs[m],outputs[n,:,0],outputs[n,:,1])
    row_indices, col_indices = linear_sum_assignment(-dists)
    for i, j in zip(row_indices, col_indices):
        curr_positions[i] = tlocs[j]
        curr_times[i] = t
        visible[dat_num,i] = 1


    dists = np.zeros((10,len(olocs)))
    for n in range(10):
        for m in range(len(olocs)):
            dists[n,m] = Ndist(olocs[m],outputs[n+10,:,0],outputs[n+10,:,1])
    row_indices, col_indices = linear_sum_assignment(-dists)
    for i, j in zip(row_indices, col_indices):
        curr_positions[i+10] = olocs[j]
        curr_times[i+10] = t
        visible[dat_num,i+10] = 1

    if len(tkeep) > 0:


        curr_positions[20] =tkeep
        curr_times[20] = t
        visible[dat_num,20] = 1

    if len(okeep) > 0:
       
        curr_positions[21] = okeep
        curr_times[21] = t
        visible[dat_num,21] = 1


    

    all_positions[dat_num] = curr_positions
    
    all_times[dat_num] = curr_times

    true_times[dat_num] = t
    



all_positions = all_positions[:dat_num]
all_times = all_times[:dat_num]
visible = visible[:dat_num]
true_times = true_times[:dat_num]
all_exog = all_exog[:dat_num]