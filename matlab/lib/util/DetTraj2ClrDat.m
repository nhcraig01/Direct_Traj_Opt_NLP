function clr = DetTraj2ClrDat(Data,i)
clr = zeros(i,3);
clr_bal = [0.1,0.1,0.9];
clr_thru = [0.9,0.1,0.1];
for k = 1:i
    if norm(Data.Det.U_hst(k,:))<1e-2
        clr(k,:) = clr_bal;
    else
        clr(k,:) = clr_thru;
    end
end
end
