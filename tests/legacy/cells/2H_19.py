def compute_out_of_phase_errors(filtered_positions, file_path):
    """
    Compute the out of phase errors for different positions
    """
    delays = np.zeros((len(filtered_positions),20))
    errors = np.zeros(len(filtered_positions))
    off_camera = np.zeros((len(filtered_positions)))
    all_errors = np.zeros((len(filtered_positions),20))
    for nn in range(30,len(filtered_positions)-30):
        delays[nn] = nn-all_times[nn,:20]
        
        h_guess = 0.5*(filtered_positions[nn,:10] + filtered_positions[nn+1,:10] )
        a_guess = 0.5*(filtered_positions[nn,10:20] + filtered_positions[nn+1,10:20])
        
        h_true = h_outfielders[nn*frames_per + int(0.5*frames_per)].reshape((10,2))
        a_true =  a_outfielders[nn*frames_per+ int(0.5*frames_per)].reshape((10,2))
        
        dists_h = np.zeros((10,10))
        for n in range(10):
            for m in range(10):
                dists_h[n,m] =np.sum(np.square(h_true[n]-h_guess[m]))
        row_indices, col_indices = linear_sum_assignment(dists_h)
        tot = np.sum([dists_h[r,c] for r,c in zip(row_indices,col_indices)])
        all_errors[nn,:10] = [dists_h[r,c] for r,c in zip(row_indices,col_indices)]
        ptot = np.sum([dists_h[r,c]>0 for r,c in zip(row_indices,col_indices)])
        
        dists_a = np.zeros((10,10))
        for n in range(10):
            for m in range(10):
                dists_a[n,m] =np.sum(np.square(a_true[n]-a_guess[m]))
        row_indices, col_indices = linear_sum_assignment(dists_a)
        tot += np.sum([dists_a[r,c] for r,c in zip(row_indices,col_indices)])
        ptot += np.sum([dists_a[r,c]>0 for r,c in zip(row_indices,col_indices)])
        errors[nn] = tot/(1e-8+ptot)
        all_errors[nn,10:] = [dists_a[r,c] for r,c in zip(row_indices,col_indices)]
        off_camera[nn] = ptot
        
    real_est = all_errors[all_errors > 0]
    real_del = delays[all_errors > 0]

    print('Percentage within 5m:')
    print(str(np.around(100*np.sum(real_est < 25)/len(real_est),2)) +'%')
    print(' ')
    print('Percentage within 10m:')
    print(str(np.around(100*np.sum(real_est < 100)/len(real_est),2)) +'%')
    print(' ')
    print('RMSE:')
    print(str(np.around(np.sqrt(np.mean(real_est)),2)) + 'm')
    print(' ')
    print('MAE:')
    print(str(np.around(np.mean(np.sqrt(real_est)),2)) + 'm')
    np.save(file_path,all_errors)
compute_out_of_phase_errors(filtered_positions, '2H_O.npy')
compute_out_of_phase_errors(filtered_positions_no_velocity,'2H_O_no_velocity.npy')
compute_in_phase_errors(filtered_positions_static, '2H_O_static.npy')
for index, positions in enumerate(processed_positions):
    print('______________')
    print(f'Results for mu = {mu_range[index]}')
    compute_out_of_phase_errors(positions, f'2H_O_mu_{mu_range[index]}.npy')