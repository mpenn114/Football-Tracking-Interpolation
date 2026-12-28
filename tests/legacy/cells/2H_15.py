processed_positions = []
mu_range = [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
for mu in mu_range:
    velocities = np.zeros((dat_num-1,2))
    for n in range(dat_num-1):
        allowed = (visible[n] == 1)&(visible[n+1] == 1)&(np.arange(22)<20)
        if np.sum(allowed) > 0:
            velocities[n] = np.mean(all_positions[n+1,allowed] - all_positions[n,allowed],0)*mu
    filtered_positions_mu = np.copy(all_positions)
    for n in range(22):
        player_vis = visible[:,n] == 1
        vis_indices = np.arange(dat_num)[player_vis]
        vis_indices = np.append(vis_indices,dat_num-1)
        for old,new in zip(vis_indices[:-1],vis_indices[1:]):
            
            tstart = all_times[old,n]
            tend = all_times[new,n]
        
            pstart = all_positions[old,n]
            pend = all_positions[new,n]
            if tend == tstart:
                continue
            if n < 20:
                tot_veloc = np.sum(velocities[old:new-1],0)
                veloc_shifts = np.cumsum(velocities[old:new-1],0)
                
                veloc_shifts = np.append([[0,0]],veloc_shifts,axis=0)

                

                filtered_positions_mu[old:new,n,0] = ((true_times[old:new,n]-tstart)/(tend-tstart))*(pend[0]-pstart[0]-tot_veloc[0]) + pstart[0] + veloc_shifts[:,0]
                filtered_positions_mu[old:new,n,1] = ((true_times[old:new,n]-tstart)/(tend-tstart))*(pend[1]-pstart[1]-tot_veloc[1]) + pstart[1] + veloc_shifts[:,1]
            else:
                filtered_positions_mu[old:new,n,0] = ((true_times[old:new,n]-tstart)/(tend-tstart))*(pend[0]-pstart[0]) + pstart[0]
                filtered_positions_mu[old:new,n,1] = ((true_times[old:new,n]-tstart)/(tend-tstart))*(pend[1]-pstart[1]) + pstart[1]
    processed_positions.append(filtered_positions_mu)
            