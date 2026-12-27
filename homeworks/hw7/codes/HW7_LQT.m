%% Optimal Control - finite-horizon LQT and constant-gain approximation
% Run this file as a script (MATLAB R2018a+).
% No Control System Toolbox is required.
% The official problem is solved with Q=diag([10 1]), R=1, P=0.
% The scalar reference is interpreted as a reference for x1; x2_ref=0.
% x0 is not stated in the question: the default is estimated from the
% instructor's plot; edit it if a precise initial condition is given.

clear; clc; close all;

%% 1. User settings and problem data
A = [-1 2; -2 0];
B = [0; 1];
C = [1 0];
Q = diag([10 1]);
R = 1;
P = zeros(2);
T = 5;
dt = 0.001;
x0 = [3.6; 2.7];             % adjustable assumed initial condition
referenceDirection = [1; 0];  % r_x(t)=[cos(2t);0]
% If scalar r is intended for BOTH states, use [1;1] instead.
runProfessorDiagnostic = true; % Separate illustrative check, NOT the answer
showFigures = 'on';           % use 'off' to run without visible windows

scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
stamp = datestr(now,'yyyymmdd_HHMMSS');
outDir = fullfile(scriptDir,['HW7_LQT_results_' stamp]);
if exist(outDir,'dir')
    outDir = [outDir '_' num2str(randi(9999))];
end
mkdir(outDir);
figureDir = fullfile(outDir,'figures');
dataDir = fullfile(outDir,'data');
mkdir(figureDir); mkdir(dataDir);

t = linspace(0,T,round(T/dt)+1).';
dt = t(2)-t(1);
p = struct('A',A,'B',B,'C',C,'Q',Q,'R',R,'P',P, ...
           'T',T,'x0',x0,'referenceDirection',referenceDirection);
opts = odeset('RelTol',1e-10,'AbsTol',1e-12,'MaxStep',0.02);

%% 2. Exact finite-horizon controller and the constant-K(0) controller
% Lewis convention:
% V(t,x) = 0.5*x'*S(t)*x - h(t)'*x + eta(t)
% -Sdot = A'*S + S*A - S*B/R*B'*S + Q
% -hdot = (A-B*K)'*h + Q*r_x
% -etadot = 0.5*r_x'*Q*r_x - 0.5*h'*B/R*B'*h
% K(t)=B'*S(t)/R, u=-K(t)*x+B'*h(t)/R
% The physical disturbance v and w are zero. h and eta are different
% quantities: they are the value-function coefficients called v,w in the
% instructor's proposed solution.

sol = solveLQT(p,t,opts);

% Reproduce the instructor's integration strategy as a numerical check:
% explicit Euler steps on the decreasing time grid, not implicit Euler.
ze = zeros(numel(t),7);
ze(end,:) = terminalData(p).';
for i = numel(t):-1:2
    ze(i-1,:) = ze(i,:) - dt*riccatiRHS(t(i),ze(i,:).',p).';
end
% Error of reverse-time explicit Euler relative to the high-accuracy ODE.
eulerSmax = max(max(abs(ze(:,1:4)-sol.z(:,1:4))));
eulerHmax = max(max(abs(ze(:,5:6)-sol.h)));
eulerEtaMax = max(abs(ze(:,7)-sol.eta));
Keuler = (B(1)*ze(:,[1 3])+B(2)*ze(:,[2 4]))/R;
eulerKmax = max(max(abs(Keuler-sol.K)));

%% 3. Numerical data and cost comparison
% J below is exactly as stated in the question (no factor 1/2).
% Half costs are also saved for consistency with Lewis.
% The approximate eta is an auxiliary coefficient, not a true value
% function for the constant-feedback controller.
metrics = [makeMetrics(sol.exact,sol,p); makeMetrics(sol.approx,sol,p)];
metrics.Method = {'Finite-horizon optimal';'Constant K(0) approximation'};
metrics = movevars(metrics,'Method','Before',1);
costIncrease = metrics.J(2)-metrics.J(1);
costIncreasePct = 100*costIncrease/max(abs(metrics.J(1)),eps);
valueJ = 2*valueAtInitial(sol,p);
valueResidual = abs(valueJ-metrics.J(1));
% Exact completion-of-squares identity for ANY admissible control:
% J_approx - J_opt = integral R*(u_approx-u_opt(t,x_approx))^2 dt.
uOptAtApproxState = -sum(sol.K.*sol.approx.x,2) + sol.h*B/R;
gapBySquare = trapz(t,R*(sol.approx.u-uOptAtApproxState).^2);
gapResidual = abs(costIncrease-gapBySquare);

trackingData = table(t,sol.ref(:,1),sol.ref(:,2), ...
 sol.exact.x(:,1),sol.exact.x(:,2),sol.exact.y,sol.exact.u, ...
 sol.approx.x(:,1),sol.approx.x(:,2),sol.approx.y,sol.approx.u, ...
 sol.exact.runningCost,sol.approx.runningCost, ...
 sol.exact.cumulativeJ,sol.approx.cumulativeJ, ...
 'VariableNames',{'t','r1','r2','x1_exact','x2_exact','y_exact','u_exact', ...
 'x1_approx','x2_approx','y_approx','u_approx','L_exact','L_approx', ...
 'Jrunning_exact','Jrunning_approx'});
coefficients = table(t,sol.z(:,1),sol.z(:,3),sol.z(:,2),sol.z(:,4), ...
 sol.K(:,1),sol.K(:,2),sol.h(:,1),sol.h(:,2),sol.eta, ...
 sol.hApprox(:,1),sol.hApprox(:,2),sol.etaApprox, ...
 'VariableNames',{'t','S11','S12','S21','S22','K1','K2','h1','h2','eta', ...
 'h1_approx','h2_approx','eta_approx'});
eulerData = array2table([t ze], 'VariableNames', ...
 {'t','S11','S21','S12','S22','h1','h2','eta'});

writetable(trackingData,fullfile(dataDir,'tracking_response.csv'));
writetable(coefficients,fullfile(dataDir,'riccati_and_feedforward.csv'));
writetable(eulerData,fullfile(dataDir,'euler_backward_check.csv'));
writetable(metrics,fullfile(dataDir,'comparison_metrics.csv'));

%% 4. Figures (vector PDF for Overleaf + PNG for quick inspection)
cols = [0.00 0.35 0.65; 0.85 0.33 0.10; 0.20 0.60 0.35];

f = newFigure(showFigures);
plot(t,sol.z(:,1),'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.z(:,3),'Color',cols(2,:),'LineWidth',1.5);
plot(t,sol.z(:,4),'Color',cols(3,:),'LineWidth',1.5);
grid on; xlabel('Time (s)'); ylabel('Riccati coefficients');
legend('S_{11}','S_{12}=S_{21}','S_{22}','Location','best');
title('Finite-horizon Riccati solution');
saveFigure(f,figureDir,'riccati_coefficients');

f = newFigure(showFigures);
plot(t,sol.K(:,1),'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.K(:,2),'Color',cols(2,:),'LineWidth',1.5);
plot(t,sol.K0(1)*ones(size(t)),'--','Color',cols(1,:),'LineWidth',1.2);
plot(t,sol.K0(2)*ones(size(t)),'--','Color',cols(2,:),'LineWidth',1.2);
grid on; xlabel('Time (s)'); ylabel('Feedback gain');
legend('K_1(t)','K_2(t)','K_1(0)','K_2(0)','Location','best');
title('Time-varying and constant feedback gains');
saveFigure(f,figureDir,'feedback_gain_comparison');

f = newFigure(showFigures);
subplot(2,1,1);
plot(t,sol.h(:,1),'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.h(:,2),'Color',cols(2,:),'LineWidth',1.5);
plot(t,sol.hApprox(:,1),'--','Color',cols(1,:),'LineWidth',1.3);
plot(t,sol.hApprox(:,2),'--','Color',cols(2,:),'LineWidth',1.3);
grid on; ylabel('h(t)'); legend('h_1 exact','h_2 exact', ...
 'h_1 approx.','h_2 approx.','Location','best');
title('Backward feedforward vector');
subplot(2,1,2);
plot(t,sol.eta,'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.etaApprox,'--','Color',cols(2,:),'LineWidth',1.3);
grid on; xlabel('Time (s)'); ylabel('\eta(t)');
legend('Exact','Approximation','Location','best');
saveFigure(f,figureDir,'feedforward_comparison');

f = newFigure(showFigures);
for j=1:2
    subplot(2,1,j);
    plot(t,sol.exact.x(:,j),'Color',cols(1,:),'LineWidth',1.5); hold on;
    plot(t,sol.approx.x(:,j),'--','Color',cols(2,:),'LineWidth',1.3);
    plot(t,sol.ref(:,j),':k','LineWidth',1.3);
    grid on; ylabel(sprintf('x_%d(t)',j));
    legend('Optimal','Constant K(0)','Reference','Location','best');
    if j==1, title('State trajectories'); end
end
xlabel('Time (s)');
saveFigure(f,figureDir,'state_comparison');

f = newFigure(showFigures);
subplot(2,1,1);
plot(t,sol.exact.y,'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.approx.y,'--','Color',cols(2,:),'LineWidth',1.3);
plot(t,cos(2*t),':k','LineWidth',1.3);
grid on; ylabel('Output y(t)');
legend('Optimal','Constant K(0)','r(t)','Location','best');
title('Output tracking');
subplot(2,1,2);
plot(t,sol.exact.y-cos(2*t),'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.approx.y-cos(2*t),'--','Color',cols(2,:),'LineWidth',1.3);
grid on; xlabel('Time (s)'); ylabel('y(t)-r(t)');
legend('Optimal','Constant K(0)','Location','best');
saveFigure(f,figureDir,'output_tracking');

f = newFigure(showFigures);
plot(t,sol.exact.u,'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.approx.u,'--','Color',cols(2,:),'LineWidth',1.3);
grid on; xlabel('Time (s)'); ylabel('u(t)');
legend('Optimal','Constant K(0)','Location','best');
title('Control input comparison');
saveFigure(f,figureDir,'control_comparison');

f = newFigure(showFigures);
plot(t,sol.exact.cumulativeJ,'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,sol.approx.cumulativeJ,'--','Color',cols(2,:),'LineWidth',1.3);
grid on; xlabel('Time (s)'); ylabel('Accumulated running cost');
legend('Optimal','Constant K(0)','Location','best');
title('Cost accumulation (problem convention)');
saveFigure(f,figureDir,'cost_comparison');

f = newFigure(showFigures);
plot(t,sol.z(:,1),'Color',cols(1,:),'LineWidth',1.5); hold on;
plot(t,ze(:,1),'--','Color',cols(2,:),'LineWidth',1.2);
grid on; xlabel('Time (s)'); ylabel('S_{11}(t)');
legend('ode45','Reverse-time explicit Euler','Location','best');
title('Numerical integration cross-check');
saveFigure(f,figureDir,'euler_check');

%% 5. Text summary for preparing the LaTeX report
summaryPath = fullfile(outDir,'summary.txt');
fid = fopen(summaryPath,'w');
assert(fid~=-1,'Could not open summary file.');
fprintf(fid,'FINITE-HORIZON LQT: OFFICIAL PROBLEM MODEL\n');
fprintf(fid,'Reference vector = [%g; %g]*cos(2*t)\n',referenceDirection);
fprintf(fid,'T=%.6f s; dt=%.6f s; assumed x0=[%.6f; %.6f]\n',T,dt,x0);
fprintf(fid,'A = %s\nB = %s\nC = %s\nQ = %s\nR = %.10g\nP = %s\n', ...
 mat2str(A),mat2str(B),mat2str(C),mat2str(Q),R,mat2str(P));
fprintf(fid,'rank([B A*B]) = %d; rank([C; C*A]) = %d\n', ...
 rank([B A*B]),rank([C;C*A]));
fprintf(fid,'S(0) = %s\nK(0) = %s\nh(0) = %s\neta(0) = %.10f\n', ...
 mat2str(sol.S0,10),mat2str(sol.K0,10),mat2str(sol.h(1,:).',10),sol.eta(1));
fprintf(fid,'S(T) = %s\nK(T) = %s\nh(T) = %s\neta(T) = %.10f\n', ...
 mat2str(reshape(sol.z(end,1:4),2,2),10),mat2str(sol.K(end,:),10),mat2str(sol.h(end,:).',10),sol.eta(end));
fprintf(fid,'h_approx(0) = %s; eta_approx(0) = %.10f\n', ...
 mat2str(sol.hApprox(1,:).',10),sol.etaApprox(1));
fprintf(fid,'Eigenvalues of A: %s\nEigenvalues of A-B*K(0): %s\n', ...
 mat2str(eig(A).',10),mat2str(eig(A-B*sol.K0).',10));
fprintf(fid,'Initial states: exact=%s, approx=%s\n', ...
 mat2str(sol.exact.x(1,:),10),mat2str(sol.approx.x(1,:),10));
fprintf(fid,'Final states: exact=%s, approx=%s\n', ...
 mat2str(sol.exact.x(end,:),10),mat2str(sol.approx.x(end,:),10));
fprintf(fid,'Initial control: exact=%.10f, approx=%.10f\n',sol.exact.u(1),sol.approx.u(1));
fprintf(fid,'Final control: exact=%.10f, approx=%.10f\n',sol.exact.u(end),sol.approx.u(end));
fprintf(fid,'J optimal (no 1/2) = %.12f\nJ approximate = %.12f\n',metrics.J);
fprintf(fid,'J/2 optimal = %.12f\nJ/2 approximate = %.12f\n',metrics.Jhalf);
fprintf(fid,'J optimal reconstructed from V(0,x0) = %.12f\n',valueJ);
fprintf(fid,'Value identity absolute residual = %.3e\n',valueResidual);
fprintf(fid,'Cost increase (approx-opt) = %.12f (%.8f percent)\n',costIncrease,costIncreasePct);
fprintf(fid,'Cost gap by completion of squares = %.12f\nGap identity residual = %.3e\n',gapBySquare,gapResidual);
fprintf(fid,'Euler vs ode45 max coefficient errors: S=%.3e, K=%.3e, h=%.3e, eta=%.3e\n', ...
 eulerSmax,eulerKmax,eulerHmax,eulerEtaMax);
fprintf(fid,'Symmetry error max |S12-S21| = %.3e\n',max(abs(sol.z(:,3)-sol.z(:,2))));
fprintf(fid,'Metrics (full results in CSV):\n');
fprintf(fid,'%s\n',evalc('disp(metrics)'));
fclose(fid);
disp(metrics);
fprintf('Optimal value cross-check: %.12f; residual: %.3e\n',valueJ,valueResidual);
fprintf('Actual cost increase: %.8f%%\n',costIncreasePct);
fprintf('Square-identity residual: %.3e\n',gapResidual);
if costIncrease < -1e-6 || valueResidual > 1e-4 || gapResidual > 1e-4
    warning('An optimality or numerical-accuracy check needs inspection.');
end

%% 6. Optional diagnostic: why the instructor plot may not match the text
% This is a separate hypothetical output-only cost, NOT the assigned
% optimization problem. Q=5*C''*C, P=2*C''*C produces approximately
% S(0)=[1.6631 0.3820;0.3820 1.2361], S11(T)=2, and eta(T)=0.7040,
% which resemble the instructor plots although the printed Q and P differ.
% This hypothesis is included solely to identify the inconsistency.
if runProfessorDiagnostic
    diagnosticDir = fullfile(outDir,'professor_plot_diagnostic');
    mkdir(diagnosticDir);
    pd = p;
    pd.Q = 5*(C.'*C);
    pd.P = 2*(C.'*C);
    pd.referenceDirection = [1;0];
    diagnostic = solveLQT(pd,t,opts);
    D = table(t,diagnostic.z(:,1),diagnostic.z(:,3),diagnostic.z(:,4), ...
        diagnostic.K(:,1),diagnostic.K(:,2),diagnostic.h(:,1), ...
        diagnostic.h(:,2),diagnostic.eta, ...
        'VariableNames',{'t','S11','S12','S22','K1','K2','h1','h2','eta'});
    writetable(D,fullfile(diagnosticDir,'hypothetical_coefficients.csv'));
    fd = fopen(fullfile(diagnosticDir,'diagnostic_summary.txt'),'w');
    assert(fd~=-1,'Could not open diagnostic file.');
    fprintf(fd,'HYPOTHETICAL PLOT-MATCHING MODEL ONLY; NOT THE STATED PROBLEM.\n');
    fprintf(fd,'Q=5*C''*C, P=2*C''*C, R=1, reference=[cos(2t);0]\n');
    fprintf(fd,'S(0)=%s\nK(0)=%s\nh(0)=%s\neta(0)=%.10f\n', ...
       mat2str(diagnostic.S0,10),mat2str(diagnostic.K0,10), ...
       mat2str(diagnostic.h(1,:).',10),diagnostic.eta(1));
    fprintf(fd,'S(T)=%s\nh(T)=%s\neta(T)=%.10f\n', ...
       mat2str(pd.P),mat2str(diagnostic.h(end,:).',10),diagnostic.eta(end));
    fclose(fd);
    f = newFigure(showFigures);
    subplot(2,1,1);
    plot(t,diagnostic.z(:,[1 3 4]),'LineWidth',1.5);
    grid on; ylabel('S(t)'); legend('S_{11}','S_{12}','S_{22}','Location','best');
    title('Hypothetical instructor-plot parameters (not official model)');
    subplot(2,1,2);
    plot(t,diagnostic.h,'LineWidth',1.5); hold on;
    plot(t,diagnostic.eta,'k--','LineWidth',1.3);
    grid on; xlabel('Time (s)'); legend('h_1','h_2','\eta','Location','best');
    saveFigure(f,diagnosticDir,'hypothetical_professor_coefficients');
end

%% 7. Save the complete numerical workspace and package for sharing
save(fullfile(dataDir,'results.mat'),'p','t','dt','sol','ze','metrics', ...
 'costIncrease','costIncreasePct','valueJ','valueResidual','gapBySquare', ...
 'gapResidual','eulerSmax','eulerKmax','eulerHmax','eulerEtaMax');
if runProfessorDiagnostic
    save(fullfile(diagnosticDir,'diagnostic.mat'),'pd','diagnostic','t');
end
% Keep a copy of this exact script with the results.
scriptFile = [mfilename('fullpath') '.m'];
if exist(scriptFile,'file'), copyfile(scriptFile,outDir); end
% ZIP the contents of the result folder, leaving the original folder intact.
zipPath = [outDir '.zip'];
items = dir(outDir);
names = {items.name};
names = names(~ismember(names,{'.','..'}));
zip(zipPath,names,outDir);
fprintf('\nResults folder: %s\nUpload this ZIP for the report:\n%s\n',outDir,zipPath);

%% Local functions
function zT = terminalData(p)
    rT = p.referenceDirection*cos(2*p.T);
    zT = [p.P(:); p.P*rT; 0.5*rT.'*p.P*rT];
end

function dz = riccatiRHS(tt,z,p)
    S = reshape(z(1:4),2,2);
    S = (S+S.')/2;
    h = z(5:6);
    rx = p.referenceDirection*cos(2*tt);
    G = (p.B*p.B.')/p.R;
    K = p.B.'*S/p.R;
    dS = -(p.A.'*S+S*p.A-S*G*S+p.Q);
    dh = -((p.A-p.B*K).'*h+p.Q*rx);
    de = -0.5*rx.'*p.Q*rx+0.5*h.'*G*h;
    dz = [dS(:);dh;de];
end

function dz = approxRHS(tt,z,p,K0)
    h = z(1:2);
    rx = p.referenceDirection*cos(2*tt);
    G = (p.B*p.B.')/p.R;
    dh = -((p.A-p.B*K0).'*h+p.Q*rx);
    de = -0.5*rx.'*p.Q*rx+0.5*h.'*G*h;
    dz = [dh;de];
end

function s = solveLQT(p,t,opts)
    [~,zb] = ode45(@(tt,z)riccatiRHS(tt,z,p),flipud(t),terminalData(p),opts);
    s.z = flipud(zb);
    s.S0 = reshape(s.z(1,1:4),2,2);
    s.K = (p.B(1)*s.z(:,[1 3])+p.B(2)*s.z(:,[2 4]))/p.R;
    s.K0 = s.K(1,:);
    s.h = s.z(:,5:6);
    s.eta = s.z(:,7);
    zT = terminalData(p);
    [~,za] = ode45(@(tt,z)approxRHS(tt,z,p,s.K0),flipud(t),zT(5:7),opts);
    za = flipud(za);
    s.hApprox = za(:,1:2);
    s.etaApprox = za(:,3);
    s.ref = cos(2*t)*p.referenceDirection.';
    Kconst = repmat(s.K0,numel(t),1);
    s.exact = simulateController(p,t,s.K,s.h,opts);
    s.approx = simulateController(p,t,Kconst,s.hApprox,opts);
end

function out = simulateController(p,t,K,h,opts)
    % Interpolation is constructed once for fast ODE45 evaluations.
    kpp = pchip(t,K.');
    hpp = pchip(t,h.');
    [~,za] = ode45(@(tt,z)closedLoopRHS(tt,z,p,kpp,hpp), ...
                   t,[p.x0;0],opts);
    out.x = za(:,1:2);
    out.y = out.x*p.C.';
    out.u = -sum(K.*out.x,2)+(h*p.B)/p.R;
    out.cumulativeJ = za(:,3);
    ref = cos(2*t)*p.referenceDirection.';
    err = out.x-ref;
    out.runningCost = sum((err*p.Q).*err,2)+p.R*out.u.^2;
    eT = err(end,:).';
    out.terminalCost = eT.'*p.P*eT;
    out.J = out.cumulativeJ(end)+out.terminalCost;
    out.Jtrapz = trapz(t,out.runningCost)+out.terminalCost;
    out.outputError = out.y-cos(2*t);
    out.t = t;
end

function dz = closedLoopRHS(tt,z,p,kpp,hpp)
    x = z(1:2);
    K = ppval(kpp,tt);
    h = ppval(hpp,tt);
    u = -K(:).'*x + p.B.'*h(:)/p.R;
    rx = p.referenceDirection*cos(2*tt);
    e = x-rx;
    dz = [p.A*x+p.B*u; e.'*p.Q*e+p.R*u^2];
end

function m = makeMetrics(out,s,p)
    t = out.t;
    e = out.x-s.ref;
    stateCost = trapz(t,sum((e*p.Q).*e,2));
    controlCost = trapz(t,p.R*out.u.^2);
    rmsError = sqrt(trapz(t,out.outputError.^2)/p.T);
    m = table(out.J,out.J/2,out.Jtrapz,stateCost,controlCost, ...
        out.terminalCost,rmsError,max(abs(out.outputError)), ...
        max(abs(out.u)),out.x(end,1),out.x(end,2), ...
        'VariableNames',{'J','Jhalf','Jtrapz','StateCost','ControlCost', ...
        'TerminalCost','RMSE_y','MaxAbsOutputError','MaxAbsU','x1_T','x2_T'});
end

function val = valueAtInitial(s,p)
    x = p.x0;
    val = 0.5*x.'*s.S0*x-s.h(1,:)*x+s.eta(1);
end

function f = newFigure(vis)
    f = figure('Color','w','Visible',vis,'Position',[100 100 850 610]);
end

function saveFigure(f,folder,name)
    drawnow;
    pdfPath = fullfile(folder,[name '.pdf']);
    pngPath = fullfile(folder,[name '.png']);
    try
        exportgraphics(f,pdfPath,'ContentType','vector');
        exportgraphics(f,pngPath,'Resolution',220);
    catch
        set(f,'PaperPositionMode','auto');
        print(f,pdfPath,'-dpdf','-bestfit');
        print(f,pngPath,'-dpng','-r220');
    end
end
