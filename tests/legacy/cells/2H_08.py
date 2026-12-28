def Filter_Positions(frame):
    b_pos = ball_pos[frame]
    tlocs = h_outfielders[frame]
    olocs = a_outfielders[frame]
    tkeep = h_gk[frame]
    okeep = a_gk[frame]
    
    
    tkept = np.zeros(20)
    tgkkept = np.zeros(2)
    for m in range(10):
        distance= np.sqrt((tlocs[2*m] - b_pos[0])**2 + (tlocs[2*m + 1] - b_pos[1])**2)
        tkept[2*m:2*(m+1)]  = distance < radius
    tgkkept[:] = np.sqrt((tkeep[0] - b_pos[0])**2 + (tkeep[1] - b_pos[1])**2) < radius
    tlocs = tlocs[tkept==1]
    tkeep = tkeep[tgkkept==1] 
    
    okept = np.zeros(20)
    ogkkept = np.zeros(2)
    for m in range(10):
        distance = np.sqrt((olocs[2*m] - b_pos[0])**2 + (olocs[2*m + 1] - b_pos[1])**2)
        okept[2*m:2*(m+1)] = distance < radius
    ogkkept[:] = np.sqrt((okeep[0] - b_pos[0])**2 + (okeep[1] - b_pos[1])**2) < radius
    olocs = olocs[okept==1]
    okeep = okeep[ogkkept==1]
    
    tlocs = tlocs.reshape((int(len(tlocs)/2),2))
    tkeep = tkeep.reshape((int(len(tkeep)/2),2))
    olocs = olocs.reshape((int(len(olocs)/2),2))
    okeep = okeep.reshape((int(len(okeep)/2),2))
    return tlocs,tkeep,olocs,okeep,b_pos