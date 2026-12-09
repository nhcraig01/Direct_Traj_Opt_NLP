function pts = makeCovEllip(mu,sigma,i,j,NDs,opts)
ND_x = NDs(1); ND_y = NDs(2);
mu = mu([i,j]);
sigma = sigma([i,j],[i,j]);
dim_mat = diag([ND_x, ND_y]);
mu = dim_mat*mu;
sigma = dim_mat * sigma * dim_mat.';
[V,D] = eig(sigma);
D = max(D,0);
radii = opts.sig_lvl*sqrt(diag(D));
t = linspace(0,2*pi,opts.pdf_npts);
circle = [cos(t);sin(t)];
pts = (V*(radii(:).*circle)) + mu;
end
