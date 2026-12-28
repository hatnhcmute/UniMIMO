classdef sscbToScbLayer < nnet.layer.Layer & nnet.layer.Formattable
    methods
        function layer = sscbToScbLayer(name)
            layer.Name = name;
            layer.Description = "SSCB -> SCB (flatten spatial)";
        end
        function Z = predict(~, X)
            H = size(X, 1);  W = size(X, 2);  C = size(X, 3);  B = size(X, 4);
            Z = reshape(stripdims(X), H*W, C, B);
            Z = dlarray(Z, 'SCB');
        end
    end
end
