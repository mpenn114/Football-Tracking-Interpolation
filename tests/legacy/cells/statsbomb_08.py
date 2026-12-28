try:
    os.mkdir('Outputs')
except:
    pass


direcs = os.listdir('open-data/data/three-sixty')



for direc in tqdm(direcs):
    # try:
    if os.path.isfile('Outputs/'  + direc):
        print(direc + ' done')
        continue

    filtered_positions_1,v_1 = Process(direc,1)
    filtered_positions_2,v_2 = Process(direc,2)
    fp = np.append(filtered_positions_1,filtered_positions_2,0)
    v=np.append(v_1,v_2,0)
    pdata,edata,event_keys = Load_Data(direc)
    if len(pdata) > len(fp):
        filtered_positions_3,v_3 = Process(direc,3)
        filtered_positions_4,v_4 = Process(direc,4)

        fp = np.append(fp,filtered_positions_3,0)
        fp = np.append(fp,filtered_positions_4,0)

        v=np.append(v,v_3,0)
        v=np.append(v,v_4,0)

    Write(direc,fp,v)
    # except Exception as e:
    #     if direc == '.ipynb_checkpoints':
    #         continue
    #     print(f'{direc} failed: {e}')
    #     break

    
    
           